// Signal flow: the data path through the tower and the particles that travel it.
//   spine        thin vertical tube through the layer centres (the forward data path / residual stream)
//   data edges   straight curves between connected layers (particles ride these)
//   skip edges   arcs bulging +X in secondary ink
//   particles    one preallocated Points pool (fixed pixel size, drawn over the glyphs: a small solid dot in
//                a background-coloured ring, so a pulse reads on dense pillars as well as on the field):
//                forward  = theme pulseFwd (ink: dark / yellow), src -> dst, count ∝ log(1 + mean |act| of src)
//                backward = theme pulseBwd, dst -> src, strength and count ∝ normalised log10 grad_norm
// Colours are read from the theme at construction (main.js rebuilds the flow on a theme change). No glow.
// Pulses are triggered by the caller only when pulse.js shouldPulse() allows it (one new live frame or
// one replay step); tick() only moves existing particles and never allocates.

import * as THREE from 'three';
import { tokens } from './theme.js';

const POOL = 4096;
const LUT = 48;                 // samples per curve (arc-length uniform)
const SPEED = 9.0;              // world units / s
const WAVE = 0.07;              // s of delay per tower step, so a pulse travels as a wave
const PX = 8;                   // particle sprite size in CSS px incl. its ring (core ~ 4.5 px)

/** Particle material: bio-electric synaptic pulse with glowing core and halo. Not
 *  depth-tested: pulses travel the spine through the middle of dense layers and must stay visible. */
function particleMaterial(pixelRatio, ring) {
  return new THREE.ShaderMaterial({
    uniforms: { uSize: { value: (PX + 2) * pixelRatio }, uRing: { value: new THREE.Color(ring) } },
    vertexShader: /* glsl */`
      uniform float uSize;
      attribute vec3 color;
      attribute float alpha;
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        vColor = color;
        vAlpha = alpha;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = alpha > 0.0 ? uSize : 0.0;
      }`,
    fragmentShader: /* glsl */`
      uniform vec3 uRing;
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float r = length(gl_PointCoord * 2.0 - 1.0);
        if (r > 1.0) discard;
        float core = 1.0 - smoothstep(0.35, 0.58, r);
        float halo = exp(-r * 3.0) * 0.85;
        float ring = 1.0 - smoothstep(0.78, 0.98, r);
        vec3 col = mix(vColor * 1.2, uRing, ring * 0.35);
        float a = vAlpha * max(core + halo * 0.45, 0.85 * ring);
        gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
        #include <colorspace_fragment>
      }`,
    transparent: true, depthTest: false, depthWrite: false,
  });
}

/** Mean |activation| of a layer = mean of unit_act (per-unit mean |act|). null if unknown. */
function meanAbsAct(st) {
  const ua = st?.unit_act;
  if (!ua || !ua.length) return null;
  let s = 0, n = 0;
  for (let i = 0; i < ua.length; i++) if (Number.isFinite(ua[i])) { s += ua[i]; n++; }
  return n ? s / n : null;
}

export class SignalFlow {
  constructor(scene3d, graph, layout) {
    this.scene3d = scene3d;
    this.layout = layout;
    this.root = new THREE.Group();
    this.root.name = 'signal-flow';
    (scene3d.fx ?? scene3d.scene ?? scene3d).add(this.root);
    this.depthOf = new Map(layout.order.map((id, i) => [id, i]));
    const T = tokens();
    this.fwd = new THREE.Color(T.pulseFwd);
    this.bwd = new THREE.Color(T.pulseBwd);
    this.bg = new THREE.Color(T.bg);
    this.pixelRatio = scene3d.renderer?.getPixelRatio?.() ?? 1;
    this.profile = { name: 'measured', density: 1, speed: 1, size: PX };

    // spine ----------------------------------------------------------------------------------------
    const ys = layout.order.map((id) => layout.get(id).y);
    if (ys.length > 1) {
      const top = ys[0] + 0.6, bot = ys[ys.length - 1] - 0.6;
      const spine = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, top - bot, 12, 1, true),
        new THREE.MeshBasicMaterial({ color: T.ink2 }));
      spine.position.y = (top + bot) / 2;
      this.root.add(spine);
    }

    // edges -> curves + LUTs ---------------------------------------------------------------------------
    this.edges = [];
    const skipMat = new THREE.LineBasicMaterial({ color: T.ink2, transparent: true, opacity: 0.75, depthWrite: false });
    for (const e of graph.edges ?? []) {
      const a = layout.get(e.src), b = layout.get(e.dst);
      if (!a || !b) continue;
      const pa = new THREE.Vector3(a.x, a.y, a.z), pb = new THREE.Vector3(b.x, b.y, b.z);
      let curve;
      if (e.kind === 'skip') {
        // arc bulging +X; bulge grows with the vertical span so nested skips do not overlap
        const span = Math.abs(a.y - b.y);
        const bulge = layout.bounds.maxW / 2 + 1.2 + span * 0.12;
        const mid = pa.clone().add(pb).multiplyScalar(0.5);
        curve = new THREE.CatmullRomCurve3([
          pa, new THREE.Vector3(bulge * 0.75, a.y - span * 0.12, 0), new THREE.Vector3(bulge, mid.y, 0),
          new THREE.Vector3(bulge * 0.75, b.y + span * 0.12, 0), pb], false, 'centripetal');
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getSpacedPoints(64)), skipMat);
        this.root.add(line);
      } else {
        curve = new THREE.CatmullRomCurve3([pa, pb]);
      }
      const pts = curve.getSpacedPoints(LUT - 1);
      const lut = new Float32Array(LUT * 3);
      pts.forEach((p, i) => { lut[i * 3] = p.x; lut[i * 3 + 1] = p.y; lut[i * 3 + 2] = p.z; });
      this.edges.push({ src: e.src, dst: e.dst, kind: e.kind, lut, len: curve.getLength(),
        depth: Math.min(this.depthOf.get(e.src) ?? 0, this.depthOf.get(e.dst) ?? 0) });
    }

    // particle pool -----------------------------------------------------------------------------------
    this.pos = new Float32Array(POOL * 3);
    this.col = new Float32Array(POOL * 3);
    this.alpha = new Float32Array(POOL);
    this.pEdge = new Int32Array(POOL).fill(-1);    // -1 = free
    this.pT = new Float32Array(POOL);              // progress along the edge (may start < 0 = delayed)
    this.pDir = new Int8Array(POOL);               // +1 forward, -1 backward
    this.pBright = new Float32Array(POOL);
    this.pKind = new Uint8Array(POOL);             // 0 forward, 1 backward
    this.cursor = 0;
    this.alive = 0;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('color', new THREE.BufferAttribute(this.col, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('alpha', new THREE.BufferAttribute(this.alpha, 1).setUsage(THREE.DynamicDrawUsage));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
    this.points = new THREE.Points(g, particleMaterial(this.pixelRatio, T.bg));
    this.points.frustumCulled = false;
    this.points.renderOrder = 30;                  // after the glyphs (not depth-tested)
    this.root.add(this.points);
  }

  /** Scenario styling changes only this renderer, never the recorded frame. */
  setScenario(name = 'measured') {
    const T = tokens();
    const profiles = {
      measured: { density: 1, speed: 1, size: PX, fwd: T.pulseFwd, bwd: T.pulseBwd },
      surge: { density: 3.4, speed: 1.45, size: 11, fwd: '#FF5C7A', bwd: T.pulseBwd },
      vanishing: { density: 0.7, speed: 0.55, size: 6, fwd: T.pulseFwd, bwd: '#4A6A78' },
      exploding: { density: 4.2, speed: 1.8, size: 12, fwd: T.pulseFwd, bwd: '#FF355E' },
      dead_path: { density: 1.25, speed: 0.75, size: 8, fwd: '#B4B4B4', bwd: '#B4B4B4' },
    };
    const p = profiles[name] ?? profiles.measured;
    const nextName = profiles[name] ? name : 'measured';
    if (this.profile.name !== nextName) {
      this.pEdge.fill(-1); this.alpha.fill(0); this.alive = 0;
      this.points.geometry.attributes.alpha.needsUpdate = true;
    }
    this.profile = { name: nextName, ...p };
    this.fwd.set(p.fwd); this.bwd.set(p.bwd);
    this.points.material.uniforms.uSize.value = p.size * this.pixelRatio;
  }

  _spawn(edgeIndex, dir, kind, bright, delay) {
    for (let tries = 0; tries < POOL; tries++) {
      const i = this.cursor;
      this.cursor = (this.cursor + 1) % POOL;
      if (this.pEdge[i] !== -1) continue;
      this.pEdge[i] = edgeIndex;
      this.pT[i] = -delay * SPEED / Math.max(this.edges[edgeIndex].len, 1e-3);
      this.pDir[i] = dir;
      this.pKind[i] = kind;
      this.pBright[i] = bright;
      this.alive++;
      return;
    }
  }

  /** Forward pass: particles along every data edge, count ∝ log(1 + mean |act| of src). */
  pulseForward(frame) {
    const L = frame?.layers;
    if (!L) return;
    for (let e = 0; e < this.edges.length; e++) {
      const E = this.edges[e];
      const m = meanAbsAct(L[E.src]);
      if (m === null || m <= 1e-12) continue;
      const base = Math.max(1, Math.min(5, Math.round(2.5 * Math.log1p(m * 4))));
      const n = Math.min(20, Math.max(1, Math.round(base * this.profile.density)));
      const bright = Math.min(1, (E.kind === 'skip' ? 0.4 : 0.85) * (this.profile.name === 'surge' ? 1.18 : 1));
      for (let j = 0; j < n; j++) this._spawn(e, 1, 0, bright, E.depth * WAVE + j * 0.03);
    }
  }

  /** Backward pass: particles dst -> src. Strength and count ∝ log10 grad_norm normalised by the
   *  run's log10 grad_norm range across layers (Store.runStats: gradLogLo/Hi over all loaded frames, so
   *  a replay step looks the same however often it is revisited); a vanishing gradient therefore sends
   *  few, dim particles. The gradient of the edge = grad_norm of its src layer (the parameters the
   *  signal arrives at), falling back to dst for parameter-free layers. */
  pulseBackward(frame, runStats = null) {
    const L = frame?.layers;
    if (!L) return;
    let lo = runStats?.gradLogLo, hi = runStats?.gradLogHi;
    if (!(Number.isFinite(lo) && Number.isFinite(hi))) {          // no store range: this frame's own
      lo = Infinity; hi = -Infinity;
      for (const st of Object.values(L)) {
        const g = st?.grad_norm;
        if (g > 0 && Number.isFinite(g)) { const lg = Math.log10(g); if (lg < lo) lo = lg; if (lg > hi) hi = lg; }
      }
      if (!Number.isFinite(lo)) return;
    }
    const span = Math.max(hi - lo, 1e-6);
    const maxDepth = this.layout.order.length;
    for (let e = 0; e < this.edges.length; e++) {
      const E = this.edges[e];
      let g = L[E.src]?.grad_norm;
      if (!(g > 0)) g = L[E.dst]?.grad_norm;
      if (!(g > 0 && Number.isFinite(g))) continue;
      const a = Math.min(1, Math.max(0, (Math.log10(g) - lo) / span));
      const n = Math.round(3 * a * this.profile.density);
      const bright = (0.12 + 0.88 * a) * (E.kind === 'skip' ? 0.5 : 1);
      for (let j = 0; j < Math.min(20, Math.max(n, a > 0.05 ? 1 : 0)); j++) {
        this._spawn(e, -1, 1, bright, (maxDepth - E.depth) * WAVE + 0.25 + j * 0.03);
      }
    }
  }

  tick(dt) {
    if (!this.alive) return;
    const pos = this.pos, col = this.col, alpha = this.alpha;
    for (let i = 0; i < POOL; i++) {
      const e = this.pEdge[i];
      if (e === -1) continue;
      const E = this.edges[e];
      this.pT[i] += (dt * SPEED * this.profile.speed) / Math.max(E.len, 1e-3);
      const t = this.pT[i];
      const o = i * 3;
      if (t >= 1) {                                   // arrived: free the slot, hide the dot
        this.pEdge[i] = -1; this.alive--;
        alpha[i] = 0;
        continue;
      }
      if (t < 0) { alpha[i] = 0; continue; }       // still waiting (wave delay)
      const u = (this.pDir[i] > 0 ? t : 1 - t) * (LUT - 1);
      const k = Math.min(LUT - 2, Math.floor(u)), f = u - k;
      const l = E.lut, a = k * 3, b = a + 3;
      pos[o] = l[a] + (l[b] - l[a]) * f;
      pos[o + 1] = l[a + 1] + (l[b + 1] - l[a + 1]) * f;
      pos[o + 2] = l[a + 2] + (l[b + 2] - l[a + 2]) * f;
      const fade = Math.min(1, t * 6, (1 - t) * 6);  // ease in/out at the ends
      const br = this.pBright[i];                      // data: strength = contrast against the field
      const c = this.pKind[i] ? this.bwd : this.fwd, g0 = this.bg;
      col[o] = g0.r + (c.r - g0.r) * br; col[o + 1] = g0.g + (c.g - g0.g) * br; col[o + 2] = g0.b + (c.b - g0.b) * br;
      alpha[i] = fade * (0.45 + 0.55 * br);
    }
    const g = this.points.geometry;
    g.attributes.position.needsUpdate = true;
    g.attributes.color.needsUpdate = true;
    g.attributes.alpha.needsUpdate = true;
  }

  dispose() {
    this.root.parent?.remove(this.root);
    this.root.traverse((o) => {
      o.geometry?.dispose?.();
      if (o.material) { o.material.map?.dispose?.(); o.material.dispose?.(); }
    });
  }
}
