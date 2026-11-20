// Layer glyphs: one small machine per layer kind. Every visual channel is bound to a recorded quantity
// from protocol.LayerStats; the binding is stated next to the code that draws it. Nothing moves for
// decoration except the chandelier "breathing" (amplitude fixed, length = data) and the alert pulse.
//
// createGlyph(node, box) -> {
//   group, pickables, update(stats, frameDelta), setSelected(bool), setHover(bool), setAlert(kind|null),
//   unitAt(intersection) -> int|null, tick(dt, t), dispose()
// }
// update() and tick() never allocate: instance matrices/colours are rewritten in place, thumbnails are
// decoded straight into the existing DataTexture buffers.

import * as THREE from 'three';
import { C, CSS, FONT } from './theme.js';
import { disposeTree } from './scene.js';
import { decodeB64Into } from './b64.js';

// ------------------------------------------------------------------------------------------------
// shared helpers
// ------------------------------------------------------------------------------------------------

const COL = {
  blue: new THREE.Color(C.blue), yellow: new THREE.Color(C.yellow), red: new THREE.Color(C.red),
  white: new THREE.Color(C.white), grey: new THREE.Color(C.grey), black: new THREE.Color(0x000000),
  deepBlue: new THREE.Color(0x0a1238),
};
const DEAD_EPS = 1e-6;                 // unit_act below this = dead unit (brief)
const TWEEN_RATE = 10;                 // 1/s: exponential approach of animated values to their targets
const _m = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _p = new THREE.Vector3();
const _s = new THREE.Vector3();
const _c = new THREE.Color();
const _up = new THREE.Vector3(0, 1, 0);

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

/** Unit colour from normalised activation a in [0,1]:
 *  hue lerps blue -> yellow, eased with smoothstep(.5,.8) (blue and yellow are complementary, so a
 *  linear mix would park most units on a neutral grey/lavender), and luminance rises as a^3 so only
 *  units near the layer's running max cross the bloom threshold. */
function unitColor(out, a) {
  const u = (a - 0.5) / 0.3;
  const t = u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
  out.copy(COL.blue).lerp(COL.yellow, t);
  return out.multiplyScalar(0.22 + 0.78 * a * a * a);
}
const finite = (x) => typeof x === 'number' && Number.isFinite(x);

/** Blue -> yellow -> white ramp, the single colour map for every 16x16 thumbnail (brief). */
function rampMaterial(texture, { billboard = false, size = 1 } = {}) {
  return new THREE.ShaderMaterial({
    uniforms: {
      map: { value: texture },
      uBlue: { value: COL.blue.clone() }, uYellow: { value: COL.yellow.clone() }, uWhite: { value: COL.white.clone() },
      uSize: { value: size }, uGain: { value: 0.8 },
    },
    defines: billboard ? { BILLBOARD: '' } : {},
    side: THREE.DoubleSide,
    transparent: true,
    vertexShader: /* glsl */`
      uniform float uSize;
      varying vec2 vUv;
      void main() {
        vUv = uv;
      #ifdef BILLBOARD
        vec4 mv = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        mv.xy += position.xy * uSize;
        gl_Position = projectionMatrix * mv;
      #else
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      #endif
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D map;
      uniform vec3 uBlue, uYellow, uWhite;
      uniform float uGain;
      varying vec2 vUv;
      void main() {
        // row 0 of the thumbnail is the top row (query 0 / image top)
        float v = texture2D(map, vec2(vUv.x, 1.0 - vUv.y)).r;
        vec3 c = v < 0.5 ? mix(uBlue, uYellow, v * 2.0) : mix(uYellow, uWhite, (v - 0.5) * 2.0);
        // thin frame so neighbouring tiles read as separate specimens
        vec2 e = min(vUv, 1.0 - vUv);
        float edge = step(min(e.x, e.y), 0.03);
        gl_FragColor = vec4(mix(c * uGain, vec3(0.95), edge * 0.35), 1.0);
      }`,
  });
}

function thumbTexture() {
  const data = new Uint8Array(256);
  const t = new THREE.DataTexture(data, 16, 16, THREE.RedFormat, THREE.UnsignedByteType);
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}

/** Unit pillar geometry: base at y=0, top at y=1; per-face shade baked into vertex colours so the
 *  pillars read as solids under an unlit (palette-pure) material: top 1.0, +x .62, +z .82, rest .4. */
function pillarGeometry() {
  const g = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
  const shade = [0.62, 0.4, 1.0, 0.4, 0.82, 0.4];   // px nx py ny pz nz
  const col = new Float32Array(g.attributes.position.count * 3);
  for (let f = 0; f < 6; f++) for (let v = 0; v < 4; v++) col.fill(shade[f], (f * 4 + v) * 3, (f * 4 + v) * 3 + 3);
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}

/** Two-line left-of-glyph label: node.label (white) over node.id (dim), right-aligned.
 *  userData.screenPx (cap height in CSS px) asks AtlasScene to keep it a constant on-screen size. */
function labelSprite(title, sub) {
  const px = 44, gap = 10, pad = 14;
  const f1 = `500 ${px}px ${FONT}`, f2 = `400 ${px}px ${FONT}`;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  ctx.font = f1; const w1 = ctx.measureText(title).width;
  ctx.font = f2; const w2 = ctx.measureText(sub).width;
  canvas.width = Math.ceil(Math.max(w1, w2)) + 2 * pad;
  canvas.height = Math.round(px * 2 + gap + 2 * pad);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.font = f1; ctx.fillStyle = CSS.white;
  ctx.fillText(title, canvas.width - pad, pad + px * 0.5);
  ctx.font = f2; ctx.fillStyle = CSS.dim;
  ctx.fillText(sub, canvas.width - pad, pad + px * 1.5 + gap);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: false }));
  s.center.set(1, 0.5);
  s.renderOrder = 20;
  s.userData.capRatio = canvas.height / (px * 0.72);
  s.userData.aspect = canvas.width / canvas.height;
  s.userData.screenPx = 7.5;       // ~11 px monospace
  s.userData.isLabel = true;
  s.scale.set(s.userData.aspect, 1, 1);
  return s;
}

/** Running-max normaliser (per layer): x / max(x seen so far). */
class RunMax {
  constructor() { this.max = 0; }
  observe(arr) { for (let i = 0; i < arr.length; i++) { const v = arr[i]; if (v > this.max && Number.isFinite(v)) this.max = v; } }
  norm(v) { return this.max > 0 && Number.isFinite(v) ? clamp01(v / this.max) : 0; }
}

// ------------------------------------------------------------------------------------------------
// pillar field: linear layers, conv channels (unit_act -> height/colour)
// ------------------------------------------------------------------------------------------------

class PillarField {
  /** k pillars on a cols x rows grid inside a (w x d) rectangle centred at (cx, cz), base at y0. */
  constructor(k, { w, d, cx = 0, cz = 0, y0 = 0, cols = Math.ceil(Math.sqrt(k)), fill = 0.42 }) {
    this.k = k;
    const rows = Math.ceil(k / cols);
    const cw = w / cols, cd = d / rows;
    this.foot = Math.min(cw, cd) * fill;
    this.x = new Float32Array(k); this.z = new Float32Array(k);
    for (let i = 0; i < k; i++) {
      this.x[i] = cx - w / 2 + cw * ((i % cols) + 0.5);
      this.z[i] = cz - d / 2 + cd * (Math.floor(i / cols) + 0.5);
    }
    this.y0 = y0;
    this.h = new Float32Array(k).fill(0.15);       // current (animated) height
    this.ht = new Float32Array(k).fill(0.15);      // target height
    this.mesh = new THREE.InstancedMesh(pillarGeometry(), new THREE.MeshBasicMaterial({ vertexColors: true }), k);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < k; i++) this.mesh.setColorAt(i, COL.grey);
    // bounds for culling + picking computed once at the tallest possible pillar (0.15 + 2.2)
    this.ht.fill(2.35); this.h.fill(2.35); this._write();
    this.mesh.computeBoundingSphere(); this.mesh.computeBoundingBox();
    this.ht.fill(0.15); this.h.fill(0.15); this._write();
    this.animating = false;
  }

  /** Pillar height = 0.15 + 2.2 * norm(unit_act) (running max per layer); colour blue -> yellow by the
   *  same normalised activation; dead units (unit_act < 1e-6) grey. (brief) */
  set(unitAct, runMax, snap) {
    const n = Math.min(this.k, unitAct ? unitAct.length : 0);
    for (let i = 0; i < this.k; i++) {
      const v = i < n ? unitAct[i] : NaN;
      const a = runMax.norm(v);
      this.ht[i] = 0.15 + 2.2 * a;
      if (!(v >= DEAD_EPS)) _c.copy(COL.grey);          // dead, missing or non-finite
      else unitColor(_c, a);
      this.mesh.setColorAt(i, _c);
    }
    this.mesh.instanceColor.needsUpdate = true;
    if (snap) { this.h.set(this.ht); this._write(); this.animating = false; } else this.animating = true;
  }

  tick(dt) {
    if (!this.animating) return;
    const k = 1 - Math.exp(-TWEEN_RATE * dt);
    let moving = false;
    for (let i = 0; i < this.k; i++) {
      const d = this.ht[i] - this.h[i];
      if (Math.abs(d) > 1e-3) { this.h[i] += d * k; moving = true; } else this.h[i] = this.ht[i];
    }
    this._write();
    this.animating = moving;
  }

  _write() {
    for (let i = 0; i < this.k; i++) {
      _p.set(this.x[i], this.y0, this.z[i]);
      _s.set(this.foot, this.h[i], this.foot);
      _m.compose(_p, _q.identity(), _s);
      this.mesh.setMatrixAt(i, _m);
    }
    this.mesh.instanceMatrix.needsUpdate = true;
  }
}

// ------------------------------------------------------------------------------------------------
// glyph factory
// ------------------------------------------------------------------------------------------------

export function createGlyph(node, box) {
  const { w, d, h } = box;
  const group = new THREE.Group();
  group.name = `glyph:${node.id}`;
  const pickables = [];
  const textures = [];
  const ticks = [];                                   // per-kind animators: fn(dt, t)
  const runMax = new RunMax();
  const sampled = node.sampled_units?.length ? node.sampled_units : null;
  const k = Math.max(1, sampled ? sampled.length : Math.min(node.n_units || 1, 128));
  const unitFromInstance = (i) => (i === null || i === undefined ? null : (sampled ? sampled[i] ?? i : i));

  // outline (brief: EdgesGeometry, white .25; selected -> yellow 1; alert -> red pulsing)
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d)),
    new THREE.LineBasicMaterial({ color: C.white, transparent: true, opacity: 0.25, depthWrite: false }));
  group.add(outline);

  // invisible hit volume for the layer as a whole (sits under unit meshes, which are picked first)
  const hitMat = new THREE.MeshBasicMaterial({ visible: false });
  const addHit = (geom, y = 0) => { const m = new THREE.Mesh(geom, hitMat); m.position.y = y; group.add(m); pickables.push(m); return m; };

  // floating label, screen-left of the glyph (iso screen-left = (-1, 0, +1))
  const label = labelSprite(node.label || node.id, node.id);
  const off = (w / 2) * 1.0 + 0.9;
  label.position.set(-off * 0.7071 - w / 2 * 0.2929, 0, off * 0.7071 + d / 2 * 0.2929);
  group.add(label);

  let update = () => {};
  let unitAt = () => null;
  const base = -h / 2;

  switch (node.kind) {
    case 'linear': {
      // base plate (footprint) + unit pillar field
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w, 0.06, d),
        new THREE.MeshStandardMaterial({ color: 0x05060a, roughness: 0.9, metalness: 0 }));
      plate.position.y = base + 0.03;
      group.add(plate);
      pickables.push(plate);
      const field = new PillarField(k, { w: w * 0.94, d: d * 0.94, y0: base + 0.06 });
      group.add(field.mesh);
      pickables.unshift(field.mesh);
      ticks.push((dt) => field.tick(dt));
      update = (st, snap) => {
        if (st?.unit_act) runMax.observe(st.unit_act);
        field.set(st?.unit_act, runMax, snap);
      };
      unitAt = (hit) => (hit.object === field.mesh ? unitFromInstance(hit.instanceId) : null);
      break;
    }

    case 'activation': {
      // collar ring: emissive intensity = mean |act| (mean of unit_act, the per-unit mean |activation|);
      // colour tints white -> red with sat_frac (full red at 20 % saturated units).
      const R = Math.min(w * 0.46, 4.6);
      const collarMat = new THREE.MeshStandardMaterial({ color: 0x0b0b0b, emissive: COL.white.clone(), emissiveIntensity: 0.3, roughness: 0.4 });
      const collar = new THREE.Mesh(new THREE.TorusGeometry(R, 0.055, 10, 96), collarMat);
      collar.rotation.x = Math.PI / 2;
      group.add(collar);
      // crown of unit ticks around the collar: tick height = 0.05 + 0.9 * norm(unit_act); colour as pillars
      const tickGeom = pillarGeometry();
      const ticksMesh = new THREE.InstancedMesh(tickGeom, new THREE.MeshBasicMaterial({ vertexColors: true }), k);
      const th = new Float32Array(k).fill(0.05), tt = new Float32Array(k).fill(0.05);
      const writeTicks = () => {
        for (let i = 0; i < k; i++) {
          const a = (i / k) * Math.PI * 2;
          _p.set(Math.cos(a) * R, 0, Math.sin(a) * R);
          _q.setFromAxisAngle(_up, -a);
          _s.set(0.06, th[i], 0.035);
          _m.compose(_p, _q, _s);
          ticksMesh.setMatrixAt(i, _m);
        }
        ticksMesh.instanceMatrix.needsUpdate = true;
      };
      th.fill(0.95); writeTicks(); ticksMesh.computeBoundingSphere(); th.fill(0.05); writeTicks();
      for (let i = 0; i < k; i++) ticksMesh.setColorAt(i, COL.grey);
      group.add(ticksMesh);
      pickables.unshift(ticksMesh);
      addHit(new THREE.CylinderGeometry(R + 0.1, R + 0.1, Math.max(h, 0.3), 32, 1, true));
      let animating = false;
      ticks.push((dt) => {
        if (!animating) return;
        const kk = 1 - Math.exp(-TWEEN_RATE * dt);
        let moving = false;
        for (let i = 0; i < k; i++) { const dd = tt[i] - th[i]; if (Math.abs(dd) > 1e-3) { th[i] += dd * kk; moving = true; } else th[i] = tt[i]; }
        writeTicks();
        animating = moving;
      });
      update = (st, snap) => {
        const ua = st?.unit_act;
        let mean = 0, n = 0;
        if (ua) {
          runMax.observe(ua);
          for (let i = 0; i < ua.length; i++) if (Number.isFinite(ua[i])) { mean += ua[i]; n++; }
          mean = n ? mean / n : 0;
        }
        collarMat.emissiveIntensity = 0.06 + 0.6 * Math.min(mean, 2.0);           // mean |act|
        collarMat.emissive.copy(COL.white).lerp(COL.red, clamp01((st?.sat_frac ?? 0) / 0.2));   // sat_frac
        for (let i = 0; i < k; i++) {
          const v = ua && i < ua.length ? ua[i] : NaN;
          const a = runMax.norm(v);
          tt[i] = 0.05 + 0.9 * a;
          if (!(v >= DEAD_EPS)) _c.copy(COL.grey); else unitColor(_c, a);
          ticksMesh.setColorAt(i, _c);
        }
        ticksMesh.instanceColor.needsUpdate = true;
        if (snap) { th.set(tt); writeTicks(); animating = false; } else animating = true;
      };
      unitAt = (hit) => (hit.object === ticksMesh ? unitFromInstance(hit.instanceId) : null);
      break;
    }

    case 'norm': {
      // translucent plate; thickness = 0.08 * act_std (clamped to [0.25, 4]) -> normalised output scale
      const plateMat = new THREE.MeshStandardMaterial({
        color: C.white, transparent: true, opacity: 0.35, roughness: 0.3, depthWrite: false,
      });
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w * 0.96, 0.08, d * 0.96), plateMat);
      group.add(plate);
      pickables.push(plate);
      let sy = 1, syT = 1;
      ticks.push((dt) => { if (Math.abs(syT - sy) > 1e-3) { sy += (syT - sy) * (1 - Math.exp(-TWEEN_RATE * dt)); plate.scale.y = sy; } });
      update = (st, snap) => {
        syT = finite(st?.act_std) ? Math.min(4, Math.max(0.25, st.act_std)) : 0.25;
        if (snap) { sy = syT; plate.scale.y = sy; }
      };
      break;
    }

    case 'conv': {
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w, 0.06, d),
        new THREE.MeshStandardMaterial({ color: 0x05060a, roughness: 0.9 }));
      plate.position.y = base + 0.03;
      group.add(plate);
      pickables.push(plate);
      // up to 8 feature-map tiles (16x16 thumbnails recorded per channel) in the front half, 2 rows x 4
      const nT = 8, perRow = 4;
      const tile = Math.min((w * 0.94) / perRow * 0.86, d * 0.21);
      const tiles = [];
      for (let i = 0; i < nT; i++) {
        const tex = thumbTexture();
        textures.push(tex);
        const mat = rampMaterial(tex);
        mat.uniforms.uGain.value = 0.5;                 // tiles are min-max normalised: keep white off the bloom
        const m = new THREE.Mesh(new THREE.PlaneGeometry(tile, tile), mat);
        m.rotation.x = -Math.PI / 2;
        const row = Math.floor(i / perRow), col = i % perRow;
        m.position.set(-w * 0.47 + (w * 0.94 / perRow) * (col + 0.5), base + 0.075, d * (0.12 + 0.24 * row));
        m.visible = false;
        group.add(m);
        tiles.push({ mesh: m, tex });
      }
      // channel pillars behind the tiles (back half), same encoding as linear
      const cols = Math.min(k, 32);
      const field = new PillarField(k, { w: w * 0.94, d: d * 0.42, cz: -d * 0.24, y0: base + 0.06, cols, fill: 0.5 });
      group.add(field.mesh);
      pickables.unshift(field.mesh);
      ticks.push((dt) => field.tick(dt));
      update = (st, snap) => {
        if (st?.unit_act) runMax.observe(st.unit_act);
        field.set(st?.unit_act, runMax, snap);
        const fm = st?.feature_maps;
        if (!fm) return;            // payload trimmed (old frame) or not recorded: keep the last tiles
        for (let i = 0; i < nT; i++) {
          const t = tiles[i];
          t.mesh.visible = i < fm.length && !!fm[i];
          if (t.mesh.visible) { decodeB64Into(fm[i], t.tex.image.data); t.tex.needsUpdate = true; }
        }
      };
      unitAt = (hit) => (hit.object === field.mesh ? unitFromInstance(hit.instanceId) : null);
      break;
    }

    case 'attention': {
      const H = Math.max(1, node.meta?.n_heads ?? node.meta?.heads ?? node.n_units ?? 1);
      const R = Math.min(w * 0.36, 3.4);
      // ring
      const ringPts = [];
      for (let i = 0; i <= 96; i++) { const a = (i / 96) * Math.PI * 2; ringPts.push(Math.cos(a) * R, 0, Math.sin(a) * R); }
      const ringG = new THREE.BufferGeometry();
      ringG.setAttribute('position', new THREE.Float32BufferAttribute(ringPts, 3));
      group.add(new THREE.Line(ringG, new THREE.LineBasicMaterial({ color: C.white, transparent: true, opacity: 0.35 })));
      // hub: where the arcs land (the layer's output / residual read-out)
      const hub = new THREE.Mesh(new THREE.OctahedronGeometry(0.16), new THREE.MeshBasicMaterial({ color: C.white }));
      group.add(hub);
      addHit(new THREE.CylinderGeometry(R + 0.5, R + 0.5, 0.2, 48));

      const heads = [];
      const T = 7;                                      // chandelier threads per head
      const thrPos = new Float32Array(H * T * 6);
      const thrCol = new Float32Array(H * T * 6);
      for (let hI = 0; hI < H; hI++) {
        const a = (hI / H) * Math.PI * 2 + Math.PI / 4;
        const hx = Math.cos(a) * R, hz = Math.sin(a) * R;
        // sphere: radius = 0.12 + 0.45 * (1 - entropy)  (entropy normalised H/log S in [0,1])
        const sMat = new THREE.MeshStandardMaterial({ color: 0x050505, emissive: COL.blue.clone(), emissiveIntensity: 1, roughness: 0.35 });
        const sphere = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), sMat);
        sphere.position.set(hx, 0, hz);
        sphere.userData.head = hI;
        group.add(sphere);
        pickables.unshift(sphere);
        // pattern tile: the head's 16x16 attention map (rows = queries), billboarded above the head
        const tex = thumbTexture();
        textures.push(tex);
        const tileMat = rampMaterial(tex, { billboard: true, size: Math.min(0.75, (2 * Math.PI * R) / H * 0.36) });
        const tileM = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), tileMat);
        tileM.position.set(hx, 1.25, hz);
        tileM.visible = false;
        tileM.frustumCulled = false;
        group.add(tileM);
        // arcs head -> hub, one per positional motif; opacity = attention mass on that motif
        const arcs = [];
        [['diag', 0.55], ['prev', 0.95], ['first', 1.35]].forEach(([key, lift]) => {
          const curve = new THREE.QuadraticBezierCurve3(
            new THREE.Vector3(hx, 0, hz), new THREE.Vector3(hx * 0.5, lift, hz * 0.5), new THREE.Vector3(0, 0, 0));
          const g = new THREE.BufferGeometry().setFromPoints(curve.getPoints(28));
          const mat = new THREE.LineBasicMaterial({ color: C.yellow, transparent: true, opacity: 0.1, depthWrite: false });
          const line = new THREE.Line(g, mat);
          group.add(line);
          arcs.push({ key, mat });
        });
        // chandelier threads hanging from the ring around the head (alternating red / yellow)
        for (let t = 0; t < T; t++) {
          const ta = (t / T) * Math.PI * 2;
          const tx = hx + Math.cos(ta) * 0.3, tz = hz + Math.sin(ta) * 0.3;
          const o = (hI * T + t) * 6;
          thrPos[o] = tx; thrPos[o + 1] = 0; thrPos[o + 2] = tz;
          thrPos[o + 3] = tx; thrPos[o + 4] = -0.3; thrPos[o + 5] = tz;
          const cc = t % 2 ? COL.yellow : COL.red;
          thrCol[o] = cc.r; thrCol[o + 1] = cc.g; thrCol[o + 2] = cc.b;
          thrCol[o + 3] = cc.r * 0.15; thrCol[o + 4] = cc.g * 0.15; thrCol[o + 5] = cc.b * 0.15;   // fade to the tip
        }
        heads.push({ sphere, sMat, tileM, tex, arcs, r: 0.3, rT: 0.3, len: 0.3, lenT: 0.3, phase: hI * 1.7 });
      }
      const thrG = new THREE.BufferGeometry();
      thrG.setAttribute('position', new THREE.BufferAttribute(thrPos, 3).setUsage(THREE.DynamicDrawUsage));
      thrG.setAttribute('color', new THREE.BufferAttribute(thrCol, 3));
      thrG.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, -1, 0), R + 2.5);
      const threads = new THREE.LineSegments(thrG, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9, depthWrite: false }));
      group.add(threads);

      ticks.push((dt, t) => {
        const kk = 1 - Math.exp(-TWEEN_RATE * dt);
        for (let hI = 0; hI < H; hI++) {
          const hd = heads[hI];
          hd.r += (hd.rT - hd.r) * kk;
          hd.sphere.scale.setScalar(hd.r);
          hd.len += (hd.lenT - hd.len) * kk;
          for (let tI = 0; tI < T; tI++) {
            // thread length = 0.25 + 1.5 * sharpness; +-12 % breathing at 0.4 Hz (amplitude fixed, not data)
            const o = (hI * T + tI) * 6;
            thrPos[o + 4] = -hd.len * (1 + 0.12 * Math.sin(t * 2.5 + hd.phase + tI * 0.9));
          }
        }
        thrG.attributes.position.needsUpdate = true;
      });

      update = (st, snap) => {
        const at = st?.attn;
        for (let hI = 0; hI < H; hI++) {
          const hd = heads[hI];
          const ent = at?.entropy?.[hI];
          const sharp = finite(ent) ? clamp01(1 - ent) : 0;        // sharpness = 1 - normalised entropy
          hd.rT = 0.12 + 0.45 * sharp;
          hd.lenT = 0.25 + 1.5 * sharp;
          hd.sMat.emissive.copy(COL.blue).lerp(COL.yellow, sharp);  // colour also follows sharpness
          hd.sMat.emissiveIntensity = finite(ent) ? 0.35 + 0.65 * sharp : 0.1;
          for (const arc of hd.arcs) {
            const mass = at?.[arc.key]?.[hI];
            arc.mat.opacity = finite(mass) ? 0.06 + 0.94 * clamp01(mass) : 0.04;
          }
          // pattern tile; a trimmed old frame (attn without patterns) keeps the last tile shown
          const pat = at?.patterns?.[hI];
          if (pat) { decodeB64Into(pat, hd.tex.image.data); hd.tex.needsUpdate = true; hd.tileM.visible = true; }
          else if (!at) hd.tileM.visible = false;
          if (snap) { hd.r = hd.rT; hd.len = hd.lenT; }
        }
      };
      unitAt = (hit) => (hit.object.userData.head ?? null);
      break;
    }

    case 'embedding': {
      // dark-blue plate + lattice of cubes; cube brightness = norm(unit_act) (running max)
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w, 0.08, d),
        new THREE.MeshStandardMaterial({ color: COL.deepBlue, emissive: COL.deepBlue, emissiveIntensity: 0.6, roughness: 0.8 }));
      plate.position.y = base + 0.04;
      group.add(plate);
      pickables.push(plate);
      const n = Math.min(k, 128);
      const g = Math.ceil(Math.sqrt(n));
      const cell = (w * 0.9) / g;
      const size = cell * 0.48;
      const cubes = new THREE.InstancedMesh(pillarGeometry(), new THREE.MeshBasicMaterial({ vertexColors: true }), n);
      for (let i = 0; i < n; i++) {
        _p.set(-w * 0.45 + cell * ((i % g) + 0.5), base + 0.08, -d * 0.45 + cell * (Math.floor(i / g) + 0.5));
        _s.set(size, size, size);
        _m.compose(_p, _q.identity(), _s);
        cubes.setMatrixAt(i, _m);
        cubes.setColorAt(i, COL.deepBlue);
      }
      cubes.computeBoundingSphere();
      group.add(cubes);
      pickables.unshift(cubes);
      update = (st) => {
        const ua = st?.unit_act;
        if (ua) runMax.observe(ua);
        for (let i = 0; i < n; i++) {
          const v = ua && i < ua.length ? ua[i] : NaN;
          const a = runMax.norm(v);
          if (!(v >= DEAD_EPS)) _c.copy(COL.grey).multiplyScalar(0.5);
          else { _c.copy(COL.deepBlue).lerp(COL.blue, clamp01(a * 1.3)); if (a > 0.8) _c.lerp(COL.white, (a - 0.8) / 0.2 * 0.6); }
          cubes.setColorAt(i, _c);
        }
        cubes.instanceColor.needsUpdate = true;
      };
      unitAt = (hit) => (hit.object === cubes ? unitFromInstance(hit.instanceId) : null);
      break;
    }

    default: {
      // pool / other: wireframe box (no per-unit stats are drawn for these kinds)
      const inner = new THREE.LineSegments(
        new THREE.WireframeGeometry(new THREE.BoxGeometry(w * 0.7, h * 0.7, d * 0.7, 2, 1, 2)),
        new THREE.LineBasicMaterial({ color: node.kind === 'pool' ? C.white : C.grey, transparent: true, opacity: 0.35 }));
      group.add(inner);
      addHit(new THREE.BoxGeometry(w, h, d));
      update = (st) => { inner.material.opacity = st ? 0.45 : 0.18; };   // dimmed when the layer has no stats
    }
  }

  // ---------------------------------------------------------------------------------------------
  // selection / alert state of the outline
  let selected = false, hover = false, alert = null;
  const restyle = () => {
    if (alert) return;                                // tick() drives the alert pulse
    outline.material.color.set(selected ? C.yellow : C.white);
    outline.material.opacity = selected ? 1 : hover ? 0.6 : 0.25;
  };

  return {
    group,
    pickables,
    /** stats: LayerStats for this layer at the cursor (or undefined). frameDelta: cursor steps moved;
     *  |delta| === 1 animates (play / live), anything else snaps (scrub jump, first load). */
    update(stats, frameDelta = 0) { update(stats, Math.abs(frameDelta) !== 1); },
    setSelected(on) { selected = !!on; restyle(); },
    setHover(on) { hover = !!on; restyle(); },
    /** kind: one of dead/saturated/vanishing_grad/exploding_grad/stalled/loss_spike, or null */
    setAlert(kind) { alert = kind || null; if (!alert) restyle(); },
    unitAt(hit) { return unitAt(hit); },
    tick(dt, t) {
      for (let i = 0; i < ticks.length; i++) ticks[i](dt, t);
      if (alert) {
        outline.material.color.copy(COL.red);
        outline.material.opacity = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t * 6.0));
      }
    },
    dispose() {
      disposeTree(group);
      for (const t of textures) t.dispose();
    },
  };
}
