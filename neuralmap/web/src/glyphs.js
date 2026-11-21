// Layer glyphs: one small machine per layer kind. Every visual channel is bound to a recorded quantity
// from protocol.LayerStats; the binding is stated next to the code that draws it. The only motion that
// is not data is the alert pulse on the outline.
//
// createGlyph(node, box, {index}) -> {      index: tower order of the layer (categorical colour)
//   group, pickables, update(stats, frameDelta, ctx), setSelected(bool), setHover(bool),
//   setAlert(kind|null), unitAt(intersection) -> int|null, tick(dt, t), dispose()
// }
// ctx (reused object, may be omitted): { unitMax, meanAbsMax, trimmed }
//   unitMax     per-layer max of unit_act over ALL loaded frames (Store.runStats) -> unit normaliser
//   meanAbsMax  per-layer max of mean |act| over all loaded frames               -> collar normaliser
//   trimmed     frame.trimmed ({payload, units}) when the store dropped heavy payloads of old frames
//
// Look (spec §2, §7): flat Lambert slabs in the layer's categorical colour, ink edge lines, viridis unit
// pillars with hairline face edges (MATLAB bar3), no glow. Colours come from the theme active at creation;
// main.js rebuilds the glyphs on a theme change.
//
// Honest states (never conflated):
//   dead unit         unit_act < 1e-6       hollow cage stub in the theme's dead tone (+ alert cap while a dead alert is on)
//   non-finite unit   unit_act NaN / null    alert-colour cap stub
//   non-finite layer  stats.nonfinite        data tinted alert colour + "Non-finite values" note
//   no data           layer missing / unsupported / unit_act absent / null act_std
//                     -> data hidden, dashed dim outline, note ("NO DATA", "UNSUPPORTED", ...)
//   trimmed payload   thumbnails / unit_act not retained for old frames -> hidden + "NOT RETAINED" note
//
// update() and tick() never allocate (instance matrices / colours rewritten in place, thumbnails decoded
// straight into the existing DataTexture buffers); note textures are built once per variant on first use.

import * as THREE from 'three';
import { tokens, layerColor, viridis, UI_FONT } from './theme.js';
import { disposeTree } from './scene.js';
import { decodeB64Into } from './b64.js';

/** Legend strings for the HUD (Task 12): how heights / colours / thumbnails are normalised. */
export const LEGEND = {
  heights: 'heights: per-layer, normalised to run max',
  colour: 'colour: viridis, 0 → run max (luminance increases monotonically)',
  thumbnails: 'thumbnails: each 16×16 tile min–max normalised on its own',
  dead: 'hollow stub = dead unit (mean |act| < 1e-6); alert-colour cap = non-finite',
};

// ------------------------------------------------------------------------------------------------
// shared helpers
// ------------------------------------------------------------------------------------------------

/** Theme colours as THREE.Color (linear), read once per glyph build. */
function palette() {
  const t = tokens();
  const c = (h) => new THREE.Color(h);
  return {
    ink: c(t.ink), ink2: c(t.ink2), grid: c(t.grid), bg: c(t.bg), accent: c(t.accent), alert: c(t.alert),
    dead: c(t.dead), edge: c(t.edge), capDim: c(t.alert).lerp(c(t.bg), 0.55),
    css: t,
  };
}
const DEAD_EPS = 1e-6;                 // unit_act below this = dead unit (brief)
const TWEEN_RATE = 10;                 // 1/s: exponential approach of animated values to their targets
const _m = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _p = new THREE.Vector3();
const _s = new THREE.Vector3();
const _c = new THREE.Color();
const _up = new THREE.Vector3(0, 1, 0);

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const finite = (x) => typeof x === 'number' && Number.isFinite(x);

// Unit / thumbnail colour map: viridis (theme.js), luminance-monotone so brightness alone orders the
// values; no stop is a neutral grey (grey tones are reserved for dead units). 256-entry LUT so update()
// never allocates.
const VLUT = Array.from({ length: 256 }, (_, i) => {
  const [r, g, b] = viridis(i / 255);
  return new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
});
function rampColor(out, a) {
  return out.copy(VLUT[Math.round(clamp01(a) * 255)]);
}
// sRGB viridis stops for the thumbnail shader (written straight to the sRGB canvas: no colour-space chunk)
const VSTOPS = Array.from({ length: 16 }, (_, i) => new THREE.Vector3(...viridis(i / 15).map((v) => v / 255)));

/** Thumbnail material: viridis like the units, framed by a thin ink2 edge. Each tile is min-max normalised
 *  on its own by the recorder (protocol.encode_u8_16x16), so tiles compare shapes, not magnitudes. */
function rampMaterial(texture, { billboard = false, size = 1, frame = '#5A5A5A' } = {}) {
  const fc = [1, 3, 5].map((i) => parseInt(frame.slice(i, i + 2), 16) / 255);   // sRGB, like the stops
  return new THREE.ShaderMaterial({
    uniforms: { map: { value: texture }, uSize: { value: size }, uStops: { value: VSTOPS },
      uFrame: { value: new THREE.Vector3(...fc) } },
    defines: billboard ? { BILLBOARD: '' } : {},
    side: THREE.DoubleSide,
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
      uniform vec3 uStops[16];
      uniform vec3 uFrame;
      varying vec2 vUv;
      vec3 ramp(float v) {
        float u = clamp(v, 0.0, 1.0) * 15.0;
        int i = int(min(floor(u), 14.0));
        return mix(uStops[i], uStops[i + 1], u - float(i));
      }
      void main() {
        // row 0 of the thumbnail is the top row (query 0 / image top)
        float v = texture2D(map, vec2(vUv.x, 1.0 - vUv.y)).r;
        vec2 e = min(vUv, 1.0 - vUv);
        float edge = step(min(e.x, e.y), 0.03);          // thin frame: tiles read as separate specimens
        gl_FragColor = vec4(mix(ramp(v), uFrame, edge), 1.0);
      }`,
  });
}

function thumbTexture() {
  const t = new THREE.DataTexture(new Uint8Array(256), 16, 16, THREE.RedFormat, THREE.UnsignedByteType);
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}

/** Unit pillar: base y=0, top y=1; per-face shade baked into vertex colours (unlit, flat like bar3). */
function pillarGeometry() {
  const g = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
  const shade = [0.8, 0.6, 1.0, 0.6, 0.9, 0.6];     // px nx py ny pz nz (linear multipliers)
  const col = new Float32Array(g.attributes.position.count * 3);
  for (let f = 0; f < 6; f++) col.fill(shade[f], f * 12, f * 12 + 12);
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}

/**
 * MeshBasicMaterial whose box faces get a hairline edge (constant ~1 px, from screen-space derivatives of
 * the face uv) in `edge` colour: the MATLAB bar3 look without per-instance line geometry. Faces narrower
 * than ~8 px fade the edge out so dense fields stay colour, not ink.
 */
function edgedMaterial(params, edge) {
  const m = new THREE.MeshBasicMaterial(params);
  const uEdge = { value: new THREE.Color(edge) };
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uEdge = uEdge;
    sh.vertexShader = `varying vec2 vEdgeUv;
${sh.vertexShader.replace('#include <uv_vertex>', '#include <uv_vertex>\n  vEdgeUv = uv;')}`;
    sh.fragmentShader = `uniform vec3 uEdge;
varying vec2 vEdgeUv;
` + sh.fragmentShader.replace('#include <opaque_fragment>', `#include <opaque_fragment>
      {
        vec2 fw = max(fwidth(vEdgeUv), vec2(1e-5));
        vec2 d = min(vEdgeUv, 1.0 - vEdgeUv) / fw;                  // px to the face border
        float e = 1.0 - smoothstep(0.35, 1.15, min(d.x, d.y));
        float big = smoothstep(6.0, 14.0, min(1.0 / fw.x, 1.0 / fw.y));   // face size in px
        gl_FragColor.rgb = mix(gl_FragColor.rgb, uEdge, e * big * 0.85);
      }`);
  };
  m.customProgramCacheKey = () => 'nm-edged';
  return m;
}

/** Hollow cage (12 thin bars of a unit cube, base y=0): the dead-unit stub reads as "empty". */
function cageGeometry(t = 0.16) {
  const parts = [];
  const bar = (sx, sy, sz, x, y, z) => parts.push(new THREE.BoxGeometry(sx, sy, sz).translate(x, y, z));
  for (const x of [-0.5 + t / 2, 0.5 - t / 2]) for (const z of [-0.5 + t / 2, 0.5 - t / 2]) bar(t, 1, t, x, 0.5, z);
  for (const y of [t / 2, 1 - t / 2]) {
    for (const z of [-0.5 + t / 2, 0.5 - t / 2]) bar(1, t, t, 0, y, z);
    for (const x of [-0.5 + t / 2, 0.5 - t / 2]) bar(t, t, 1, x, y, 0);
  }
  const pos = [], idx = [];
  let base = 0;
  for (const p of parts) {
    const a = p.attributes.position.array;
    for (let i = 0; i < a.length; i++) pos.push(a[i]);
    for (let i = 0; i < p.index.count; i++) idx.push(p.index.array[i] + base);
    base += p.attributes.position.count;
    p.dispose();
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  return g;
}

const MARKERS = ['square', 'circle', 'triangle', 'diamond'];

/** Right-aligned text lines (UI type). `marker` {color, cycle}: a layer-colour key to the left of the
 *  first line whose shape changes once the categorical palette cycles (spec §2). */
function makeTextTexture(lines, colors, px = 44, marker = null) {
  const pad = 14, gap = 10;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const fonts = lines.map((_, i) => `${i === 0 ? 500 : 400} ${px}px ${UI_FONT}`);
  let w = 0;
  lines.forEach((l, i) => { ctx.font = fonts[i]; w = Math.max(w, ctx.measureText(l).width); });
  const mk = marker ? Math.round(px * 0.62) : 0, mgap = marker ? Math.round(px * 0.4) : 0;
  canvas.width = Math.ceil(w) + 2 * pad + mk + mgap;
  canvas.height = Math.round(lines.length * px + (lines.length - 1) * gap + 2 * pad);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  lines.forEach((l, i) => {
    ctx.font = fonts[i];
    ctx.fillStyle = colors[i];
    ctx.fillText(l, canvas.width - pad, pad + px * (i + 0.5) + gap * i);
  });
  if (marker) {
    ctx.font = fonts[0];
    const cx = canvas.width - pad - ctx.measureText(lines[0]).width - mgap - mk / 2, cy = pad + px * 0.5, r = mk / 2;
    ctx.fillStyle = marker.color;
    ctx.beginPath();
    const shape = MARKERS[marker.cycle % MARKERS.length];
    if (shape === 'square') ctx.rect(cx - r, cy - r, 2 * r, 2 * r);
    else if (shape === 'circle') ctx.arc(cx, cy, r, 0, Math.PI * 2);
    else if (shape === 'triangle') { ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r, cy + r * 0.85); ctx.lineTo(cx - r, cy + r * 0.85); }
    else { ctx.moveTo(cx, cy - r * 1.15); ctx.lineTo(cx + r, cy); ctx.lineTo(cx, cy + r * 1.15); ctx.lineTo(cx - r, cy); }
    ctx.closePath();
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearMipmapLinearFilter;   // minified on screen: mipmaps keep strokes
  tex.generateMipmaps = true;
  tex.userData = { aspect: canvas.width / canvas.height, capRatio: canvas.height / (px * 0.72), rows: lines.length };
  return tex;
}

/** Constant-screen-size sprite (AtlasScene registers userData.screenPx sprites on the label layer). */
function screenSprite(tex, px) {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: false }));
  s.center.set(1, 0.5);
  s.renderOrder = 20;
  s.userData.capRatio = tex.userData.capRatio;
  s.userData.aspect = tex.userData.aspect;
  s.userData.screenPx = px;
  s.scale.set(tex.userData.aspect, 1, 1);
  return s;
}

const NOTE_TEXT = {                           // [text, theme token]
  nodata: ['No data', 'ink2'], unsupported: ['Unsupported · not recorded', 'ink2'],
  nounits: ['No unit data', 'ink2'], unitsTrimmed: ['Unit data not retained', 'ink2'],
  thumbsTrimmed: ['Thumbnails not retained', 'ink2'], nonfinite: ['Non-finite values', 'alert'],
};

// ------------------------------------------------------------------------------------------------
// unit field: pillars (alive), cages (dead), caps (non-finite, or dead while a dead alert is active)
// ------------------------------------------------------------------------------------------------

const S_HIDDEN = 0, S_ALIVE = 1, S_DEAD = 2, S_NAN = 3;

class UnitField {
  /**
   * k units at positions (x[i], z[i]) with base y0; heights in [hMin, hMax] (inside the outline box).
   * opts.angles: per-unit yaw (ring layouts); opts.fixedH: constant height (embedding cubes).
   */
  constructor(k, x, z, { y0, hMin, hMax, foot, footZ = foot, angles = null, fixedH = null, pal }) {
    Object.assign(this, { k, x, z, y0, hMin, hMax, foot, footZ, angles, fixedH, pal });
    this.stubH = Math.min(hMin * 1.6, hMax);
    this.h = new Float32Array(k).fill(hMin);
    this.ht = new Float32Array(k).fill(hMin);
    this.state = new Uint8Array(k);
    this.alertDead = false;
    const mk = (geom, mat) => {
      const m = new THREE.InstancedMesh(geom, mat, k);
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      return m;
    };
    this.pillars = mk(pillarGeometry(), edgedMaterial({ vertexColors: true }, pal.edge));
    this.cages = mk(cageGeometry(), new THREE.MeshBasicMaterial({ color: pal.dead }));
    this.caps = mk(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    for (let i = 0; i < k; i++) { this.pillars.setColorAt(i, VLUT[0]); this.caps.setColorAt(i, pal.alert); }
    // bounds once at the tallest possible extent (picking + culling never recompute them)
    this.state.fill(S_ALIVE); this.h.fill(fixedH ?? hMax); this._write();
    for (const m of [this.pillars, this.cages, this.caps]) { m.computeBoundingSphere(); m.computeBoundingBox(); }
    this.state.fill(S_HIDDEN); this._write();
    this.meshes = [this.pillars, this.cages, this.caps];
    this.animating = false;
  }

  /** unitAct: per-unit mean |act|; norm: run max for this layer; nonfinite: layer flag. */
  set(unitAct, norm, nonfinite, snap) {
    const n = unitAct ? Math.min(this.k, unitAct.length) : 0;
    for (let i = 0; i < this.k; i++) {
      if (i >= n) { this.state[i] = S_HIDDEN; continue; }
      const v = unitAct[i];
      if (!Number.isFinite(v)) { this.state[i] = S_NAN; continue; }
      if (v < DEAD_EPS) { this.state[i] = S_DEAD; continue; }
      this.state[i] = S_ALIVE;
      const a = norm > 0 ? clamp01(v / norm) : 0;
      // height = hMin + (hMax - hMin) * unit_act / run max  (fits inside the layer's outline box)
      this.ht[i] = this.fixedH ?? this.hMin + (this.hMax - this.hMin) * a;
      rampColor(_c, a);                                     // colour = same normalised activation
      if (nonfinite) _c.lerp(this.pal.alert, 0.55);         // layer reported non-finite stats
      this.pillars.setColorAt(i, _c);
    }
    this.pillars.instanceColor.needsUpdate = true;
    this._caps();
    if (snap) { this.h.set(this.ht); this._write(); this.animating = false; } else { this.animating = true; this._write(); }
  }

  setDeadAlert(on) { if (this.alertDead !== on) { this.alertDead = on; this._caps(); this._write(); } }

  _caps() {
    for (let i = 0; i < this.k; i++) {
      if (this.state[i] === S_NAN) this.caps.setColorAt(i, this.pal.alert);
      else if (this.state[i] === S_DEAD) this.caps.setColorAt(i, this.pal.capDim);
    }
    this.caps.instanceColor.needsUpdate = true;
  }

  tick(dt) {
    if (!this.animating) return;
    const kk = 1 - Math.exp(-TWEEN_RATE * dt);
    let moving = false;
    for (let i = 0; i < this.k; i++) {
      const d = this.ht[i] - this.h[i];
      if (Math.abs(d) > 1e-3) { this.h[i] += d * kk; moving = true; } else this.h[i] = this.ht[i];
    }
    this._write();
    this.animating = moving;
  }

  _place(mesh, i, sx, sy, sz, y) {
    _p.set(this.x[i], y, this.z[i]);
    if (this.angles) _q.setFromAxisAngle(_up, this.angles[i]); else _q.identity();
    _s.set(sx, sy, sz);
    mesh.setMatrixAt(i, _m.compose(_p, _q, _s));
  }

  _write() {
    const f = this.foot, fz = this.footZ, y0 = this.y0;
    for (let i = 0; i < this.k; i++) {
      const st = this.state[i];
      this._place(this.pillars, i, st === S_ALIVE ? f : 0, st === S_ALIVE ? Math.max(this.h[i], 1e-3) : 0, st === S_ALIVE ? fz : 0, y0);
      const stub = st === S_DEAD || st === S_NAN;
      this._place(this.cages, i, st === S_DEAD ? f : 0, st === S_DEAD ? this.stubH : 0, st === S_DEAD ? fz : 0, y0);
      const cap = st === S_NAN || (st === S_DEAD && this.alertDead);
      this._place(this.caps, i, cap ? f * 1.06 : 0, cap ? 0.045 : 0, cap ? fz * 1.06 : 0, y0 + (stub ? this.stubH : 0));
    }
    for (const m of [this.pillars, this.cages, this.caps]) m.instanceMatrix.needsUpdate = true;
  }

  setVisible(on) { for (const m of this.meshes) m.visible = on; }
}

/** Grid positions for k units over a (w x d) rectangle centred at (cx, cz). */
function grid(k, w, d, { cx = 0, cz = 0, cols = Math.ceil(Math.sqrt(k)) } = {}) {
  const rows = Math.ceil(k / cols), cw = w / cols, cd = d / rows;
  const x = new Float32Array(k), z = new Float32Array(k);
  for (let i = 0; i < k; i++) {
    x[i] = cx - w / 2 + cw * ((i % cols) + 0.5);
    z[i] = cz - d / 2 + cd * (Math.floor(i / cols) + 0.5);
  }
  return { x, z, cell: Math.min(cw, cd) };
}

// ------------------------------------------------------------------------------------------------
// glyph factory
// ------------------------------------------------------------------------------------------------

export function createGlyph(node, box, { index = 0 } = {}) {
  const { w, d, h } = box;
  const P = palette();
  const lc = layerColor(index);                // categorical layer colour (+ marker cycle)
  const layerCol = new THREE.Color(lc.color);
  const slabMat = () => new THREE.MeshLambertMaterial({ color: layerCol });
  const group = new THREE.Group();
  group.name = `glyph:${node.id}`;
  const pickables = [];
  const textures = [];
  const ticks = [];
  const sampled = node.sampled_units?.length ? node.sampled_units : null;
  const k = Math.max(1, sampled ? sampled.length : Math.min(node.n_units || 1, 128));
  const unitFromInstance = (i) => (i === null || i === undefined ? null : (sampled ? sampled[i] ?? i : i));
  const unsupported = !!node.meta?.unsupported;
  const base = -h / 2;                 // bottom of the outline box
  const top = h / 2;                   // nothing may rise above this
  const PLATE = 0.06;                  // base plates are inset 1 % so their edges never z-fight the outline

  // outlines: solid (data present) and dashed dim (no data)
  const boxEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d));
  const outline = new THREE.LineSegments(boxEdges,
    new THREE.LineBasicMaterial({ color: P.ink, transparent: true, opacity: 0.3, depthWrite: false }));
  const dashed = new THREE.LineSegments(boxEdges.clone(),
    new THREE.LineDashedMaterial({ color: P.ink2, transparent: true, opacity: 0.6, dashSize: 0.18, gapSize: 0.14, depthWrite: false }));
  dashed.computeLineDistances();
  dashed.visible = false;
  group.add(outline, dashed);

  const hitMat = new THREE.MeshBasicMaterial({ visible: false });
  const addHit = (geom, y = 0) => { const m = new THREE.Mesh(geom, hitMat); m.position.y = y; group.add(m); pickables.push(m); return m; };
  addHit(new THREE.BoxGeometry(w, h, d));      // whole-layer pick volume (unit meshes are tested first)

  // label (node.label over node.id) and a note line below it, screen-left of the glyph
  const off = w / 2 + 0.9;
  const lx = -off * 0.7071 - (w / 2) * 0.2929, lz = off * 0.7071 + (d / 2) * 0.2929;
  const labelTex = makeTextTexture([node.label || node.id, node.id], [P.css.ink, P.css.ink2], 44, lc);
  const label = screenSprite(labelTex, 8.5);
  label.position.set(lx, 0, lz);
  group.add(label);
  const noteTex = {};
  const note = screenSprite(makeTextTexture(['·'], [P.css.ink2]), 8);
  textures.push(note.material.map);
  note.visible = false;
  group.add(note);
  let noteKey = null;
  const setNote = (key) => {
    if (key === noteKey) return;
    noteKey = key;
    if (!key) { note.visible = false; return; }
    if (!noteTex[key]) { noteTex[key] = makeTextTexture([NOTE_TEXT[key][0]], [P.css[NOTE_TEXT[key][1]]]); textures.push(noteTex[key]); }
    const t = noteTex[key];
    note.material.map = t;
    note.userData.aspect = t.userData.aspect;  // AtlasScene reads aspect from userData on every resize
    note.userData.capRatio = t.userData.capRatio;
    note.scale.x = note.scale.y * t.userData.aspect;
    note.visible = true;
  };
  // the note hangs just below the two-row label (sprite centre shifted by ~2 of its own heights)
  note.position.set(lx, 0, lz);
  note.center.set(1, 2.1);

  const setNoData = (key) => {                 // key null = data present
    const on = !!key;
    outline.visible = !on;
    dashed.visible = on;
    if (on) setNote(key);
    return on;
  };

  let update = () => {};
  let unitAt = () => null;
  let deadAlertTarget = null;                  // UnitField that shows dead caps on a 'dead' alert

  const unitState = (st, ctx) => {
    if (unsupported) return 'unsupported';
    if (!st) return 'nodata';
    if (!st.unit_act) return ctx?.trimmed?.units ? 'unitsTrimmed' : 'nounits';
    return null;
  };

  switch (node.kind) {
    case 'linear':
    case 'conv': {
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w * 0.99, PLATE, d * 0.99), slabMat());
      plate.position.y = base + PLATE / 2;
      group.add(plate);
      const conv = node.kind === 'conv';
      // conv: channel pillars in the back half, feature-map tiles in the front half
      const G = conv ? grid(k, w * 0.94, d * 0.42, { cz: -d * 0.24, cols: Math.min(k, 32) }) : grid(k, w * 0.94, d * 0.94);
      const field = new UnitField(k, G.x, G.z, {
        y0: base + PLATE, hMin: 0.08, hMax: top - 0.04 - (base + PLATE), foot: G.cell * (conv ? 0.5 : 0.42), pal: P,
      });
      field.meshes.forEach((m) => group.add(m));
      pickables.unshift(field.pillars, field.cages, field.caps);
      deadAlertTarget = field;
      ticks.push((dt) => field.tick(dt));
      const tiles = [];
      if (conv) {
        const nT = 8, perRow = 4;
        const tile = Math.min((w * 0.94) / perRow * 0.86, d * 0.21);
        for (let i = 0; i < nT; i++) {
          const tex = thumbTexture();
          textures.push(tex);
          const m = new THREE.Mesh(new THREE.PlaneGeometry(tile, tile), rampMaterial(tex, { frame: P.css.ink2 }));
          m.rotation.x = -Math.PI / 2;
          m.position.set(-w * 0.47 + (w * 0.94 / perRow) * ((i % perRow) + 0.5), base + PLATE + 0.015, d * (0.12 + 0.24 * Math.floor(i / perRow)));
          m.visible = false;
          group.add(m);
          tiles.push({ mesh: m, tex });
        }
      }
      update = (st, snap, ctx) => {
        const nd = unitState(st, ctx);
        setNoData(nd);
        field.setVisible(!nd);
        if (!nd) field.set(st.unit_act, ctx?.unitMax ?? 0, !!st.nonfinite, snap);
        let thumbNote = null;
        if (conv) {
          const fm = st?.feature_maps;
          if (fm) {
            for (let i = 0; i < tiles.length; i++) {
              const t = tiles[i];
              t.mesh.visible = i < fm.length && !!fm[i];
              if (t.mesh.visible) { decodeB64Into(fm[i], t.tex.image.data); t.tex.needsUpdate = true; }
            }
          } else {
            for (const t of tiles) t.mesh.visible = false;      // never show stale tiles
            if (st && ctx?.trimmed?.payload) thumbNote = 'thumbsTrimmed';
          }
        }
        if (!nd) setNote(st?.nonfinite ? 'nonfinite' : thumbNote);
      };
      unitAt = (hit) => (field.meshes.includes(hit.object) ? unitFromInstance(hit.instanceId) : null);
      break;
    }

    case 'activation': {
      // collar ring near the bottom of the box; crown of unit ticks rising inside the box
      const R = Math.min(w * 0.46, 4.6);
      const y0 = base + 0.08;
      const collarMat = new THREE.MeshBasicMaterial({ color: P.ink.clone() });
      const collar = new THREE.Mesh(new THREE.TorusGeometry(R, 0.045, 10, 96), collarMat);
      collar.rotation.x = Math.PI / 2;
      collar.position.y = y0;
      group.add(collar);
      const x = new Float32Array(k), z = new Float32Array(k), ang = new Float32Array(k);
      for (let i = 0; i < k; i++) { const a = (i / k) * Math.PI * 2; x[i] = Math.cos(a) * R; z[i] = Math.sin(a) * R; ang[i] = -a; }
      const field = new UnitField(k, x, z, { y0, hMin: 0.04, hMax: top - 0.04 - y0, foot: 0.06, footZ: 0.035, angles: ang, pal: P });
      field.meshes.forEach((m) => group.add(m));
      pickables.unshift(field.pillars, field.cages, field.caps);
      deadAlertTarget = field;
      ticks.push((dt) => field.tick(dt));
      update = (st, snap, ctx) => {
        const nd = unitState(st, ctx);
        setNoData(nd);
        field.setVisible(!nd);
        collar.visible = !nd;
        if (nd) return;
        const ua = st.unit_act;
        let mean = 0, n = 0;
        for (let i = 0; i < ua.length; i++) if (Number.isFinite(ua[i])) { mean += ua[i]; n++; }
        mean = n ? mean / n : 0;
        // collar contrast = layer mean |act| relative to its own run max (grid tone -> full ink); tinted
        // towards the alert colour with sat_frac (fully at 20 % saturated)
        const rel = ctx?.meanAbsMax > 0 ? clamp01(mean / ctx.meanAbsMax) : 0;
        collarMat.color.copy(P.grid).lerp(P.ink, 0.15 + 0.85 * rel).lerp(P.alert, clamp01((st.sat_frac ?? 0) / 0.2));
        if (st.nonfinite) collarMat.color.copy(P.alert);
        field.set(ua, ctx?.unitMax ?? 0, !!st.nonfinite, snap);
        setNote(st.nonfinite ? 'nonfinite' : null);
      };
      unitAt = (hit) => (field.meshes.includes(hit.object) ? unitFromInstance(hit.instanceId) : null);
      break;
    }

    case 'norm': {
      // translucent plate in the layer colour (opacity .55); thickness = 0.08 * act_std (clamped [0.25, 4]) -> the
      // output scale the norm produces. Max thickness 0.32 < box height 0.4.
      const plateMat = new THREE.MeshLambertMaterial({ color: layerCol.clone(), transparent: true, opacity: 0.55, depthWrite: false });
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w * 0.96, 0.08, d * 0.96), plateMat);
      group.add(plate);
      let sy = 1, syT = 1;
      ticks.push((dt) => { if (Math.abs(syT - sy) > 1e-3) { sy += (syT - sy) * (1 - Math.exp(-TWEEN_RATE * dt)); plate.scale.y = sy; } });
      update = (st, snap) => {
        const nd = unsupported ? 'unsupported' : !st || !finite(st.act_std) ? 'nodata' : null;
        setNoData(nd);
        plate.visible = !nd;
        if (nd) return;
        syT = Math.min(4, Math.max(0.25, st.act_std));
        if (snap) { sy = syT; plate.scale.y = sy; }
        plateMat.color.copy(st.nonfinite ? P.alert : layerCol);
        setNote(st.nonfinite ? 'nonfinite' : null);
      };
      break;
    }

    case 'attention': {
      const H = Math.max(1, node.meta?.n_heads ?? node.meta?.heads ?? 1);
      const R = Math.min(w * 0.36, 3.4);
      const ringY = base + 0.92;                 // ring low in the box: threads hang below, arcs/tiles above
      const parts = new THREE.Group();
      group.add(parts);
      const ringPts = [];
      for (let i = 0; i <= 96; i++) { const a = (i / 96) * Math.PI * 2; ringPts.push(Math.cos(a) * R, ringY, Math.sin(a) * R); }
      const ringG = new THREE.BufferGeometry();
      ringG.setAttribute('position', new THREE.Float32BufferAttribute(ringPts, 3));
      parts.add(new THREE.Line(ringG, new THREE.LineBasicMaterial({ color: P.ink2, transparent: true, opacity: 0.7 })));
      const hub = new THREE.Mesh(new THREE.OctahedronGeometry(0.14), new THREE.MeshBasicMaterial({ color: P.ink }));
      hub.position.y = ringY;
      parts.add(hub);

      const heads = [];
      const T = 7;
      const lenMax = (ringY - base - 0.04);      // threads stay inside the box
      const thrPos = new Float32Array(H * T * 6);
      const thrCol = new Float32Array(H * T * 6);
      // constant sphere material: sharpness is encoded by radius only (no brightness channel)
      const sMat = slabMat();
      const tileSize = Math.min(0.62, (2 * Math.PI * R) / H * 0.36);
      for (let hI = 0; hI < H; hI++) {
        const a = (hI / H) * Math.PI * 2 + Math.PI / 4;
        const hx = Math.cos(a) * R, hz = Math.sin(a) * R;
        const sphere = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), sMat);
        sphere.position.set(hx, ringY, hz);
        sphere.userData.head = hI;
        parts.add(sphere);
        pickables.unshift(sphere);
        // pattern tile: the head's 16x16 attention map (rows = queries), billboarded above the head
        const tex = thumbTexture();
        textures.push(tex);
        const tileM = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), rampMaterial(tex, { billboard: true, size: tileSize, frame: P.css.ink2 }));
        tileM.position.set(hx, top - tileSize / 2 - 0.05, hz);
        tileM.visible = false;
        tileM.frustumCulled = false;
        parts.add(tileM);
        // arcs head -> hub, one per positional motif; opacity = attention mass on that motif
        const arcs = [];
        [['diag', 0.25], ['prev', 0.42], ['first', 0.6]].forEach(([key, lift]) => {
          const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(hx, ringY, hz),
            new THREE.Vector3(hx * 0.5, ringY + lift, hz * 0.5), new THREE.Vector3(0, ringY, 0));
          const mat = new THREE.LineBasicMaterial({ color: P.accent, transparent: true, opacity: 0.1, depthWrite: false });
          parts.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(28)), mat));
          arcs.push({ key, mat });
        });
        for (let t = 0; t < T; t++) {
          const ta = (t / T) * Math.PI * 2;
          const tx = hx + Math.cos(ta) * 0.26, tz = hz + Math.sin(ta) * 0.26;
          const o = (hI * T + t) * 6;
          thrPos[o] = tx; thrPos[o + 1] = ringY; thrPos[o + 2] = tz;
          thrPos[o + 3] = tx; thrPos[o + 4] = ringY - 0.1; thrPos[o + 5] = tz;
          const cc = P.ink2, cb = P.bg;           // ink2 at the head, fading into the background below
          thrCol[o] = cc.r; thrCol[o + 1] = cc.g; thrCol[o + 2] = cc.b;
          thrCol[o + 3] = cc.r + (cb.r - cc.r) * 0.8; thrCol[o + 4] = cc.g + (cb.g - cc.g) * 0.8; thrCol[o + 5] = cc.b + (cb.b - cc.b) * 0.8;
        }
        heads.push({ sphere, tileM, tex, arcs, r: 0.12, rT: 0.12, len: 0.1, lenT: 0.1, valid: false });
      }
      const thrG = new THREE.BufferGeometry();
      thrG.setAttribute('position', new THREE.BufferAttribute(thrPos, 3).setUsage(THREE.DynamicDrawUsage));
      thrG.setAttribute('color', new THREE.BufferAttribute(thrCol, 3));
      thrG.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), R + h);
      parts.add(new THREE.LineSegments(thrG, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9, depthWrite: false })));

      let animating = false;
      const writeHeads = () => {
        for (let hI = 0; hI < H; hI++) {
          const hd = heads[hI];
          hd.sphere.scale.setScalar(hd.r);
          for (let tI = 0; tI < T; tI++) thrPos[(hI * T + tI) * 6 + 4] = ringY - (hd.valid ? hd.len : 0);
        }
        thrG.attributes.position.needsUpdate = true;
      };
      ticks.push((dt) => {
        if (!animating) return;                  // idle: nothing re-uploaded
        const kk = 1 - Math.exp(-TWEEN_RATE * dt);
        let moving = false;
        for (let hI = 0; hI < H; hI++) {
          const hd = heads[hI];
          const dr = hd.rT - hd.r, dl = hd.lenT - hd.len;
          if (Math.abs(dr) > 1e-3 || Math.abs(dl) > 1e-3) { hd.r += dr * kk; hd.len += dl * kk; moving = true; }
          else { hd.r = hd.rT; hd.len = hd.lenT; }
        }
        writeHeads();
        animating = moving;
      });

      update = (st, snap, ctx) => {
        const at = st?.attn;
        const nd = unsupported ? 'unsupported' : !at ? 'nodata' : null;
        setNoData(nd);
        parts.visible = !nd;
        if (nd) return;
        const trimmed = !at.patterns;
        for (let hI = 0; hI < H; hI++) {
          const hd = heads[hI];
          const ent = at.entropy?.[hI];
          hd.valid = finite(ent);
          hd.sphere.visible = hd.valid;
          const sharp = hd.valid ? clamp01(1 - ent) : 0;          // sharpness = 1 - normalised entropy
          hd.rT = 0.12 + 0.45 * sharp;                             // radius 0.12 + 0.45 * (1 - entropy)
          hd.lenT = 0.06 + (lenMax - 0.06) * sharp;                // thread length grows with sharpness
          for (const arc of hd.arcs) {
            const mass = at[arc.key]?.[hI];
            arc.mat.opacity = finite(mass) ? 0.06 + 0.94 * clamp01(mass) : 0;
          }
          const pat = at.patterns?.[hI];
          hd.tileM.visible = !!pat;                                 // trimmed -> hidden, never stale
          if (pat) { decodeB64Into(pat, hd.tex.image.data); hd.tex.needsUpdate = true; }
        }
        if (snap) { for (const hd of heads) { hd.r = hd.rT; hd.len = hd.lenT; } writeHeads(); animating = false; } else animating = true;
        setNote(st.nonfinite ? 'nonfinite' : trimmed && ctx?.trimmed?.payload ? 'thumbsTrimmed' : null);
      };
      unitAt = (hit) => (hit.object.userData.head ?? null);
      break;
    }

    case 'embedding': {
      // slab in the layer colour + lattice of cubes; cube colour = unit_act / run max (constant cube size)
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w * 0.99, 0.08, d * 0.99), slabMat());
      plate.position.y = base + 0.04;
      group.add(plate);
      const n = Math.min(k, 128);
      const G = grid(n, w * 0.9, d * 0.9);
      const size = Math.min(G.cell * 0.48, top - 0.04 - (base + 0.08));
      const field = new UnitField(n, G.x, G.z, { y0: base + 0.08, hMin: size, hMax: size, foot: size, fixedH: size, pal: P });
      field.meshes.forEach((m) => group.add(m));
      pickables.unshift(field.pillars, field.cages, field.caps);
      deadAlertTarget = field;
      update = (st, snap, ctx) => {
        const nd = unitState(st, ctx);
        setNoData(nd);
        field.setVisible(!nd);
        if (nd) return;
        field.set(st.unit_act, ctx?.unitMax ?? 0, !!st.nonfinite, true);
        setNote(st.nonfinite ? 'nonfinite' : null);
      };
      unitAt = (hit) => (field.meshes.includes(hit.object) ? unitFromInstance(hit.instanceId) : null);
      break;
    }

    default: {
      // pool / other: wireframe box; no per-unit statistics are drawn for these kinds
      const inner = new THREE.LineSegments(
        new THREE.WireframeGeometry(new THREE.BoxGeometry(w * 0.7, h * 0.7, d * 0.7, 2, 1, 2)),
        new THREE.LineBasicMaterial({ color: node.kind === 'pool' ? P.ink : P.ink2, transparent: true, opacity: 0.35 }));
      group.add(inner);
      update = (st) => {
        const nd = unsupported ? 'unsupported' : !st ? 'nodata' : null;
        setNoData(nd);
        inner.material.opacity = nd ? 0.12 : 0.4;
        if (!nd) setNote(st.nonfinite ? 'nonfinite' : null);
      };
    }
  }

  // ---------------------------------------------------------------------------------------------
  let selected = false, hover = false, alert = null;
  // PiP pass (AtlasScene._renderPip): neutral outline, then restore whatever the main view shows
  const saved = { oc: new THREE.Color(), oo: 0, dc: new THREE.Color(), do: 0 };
  group.userData.pipStyle = (on) => {
    const om = outline.material, dm = dashed.material;
    if (on) {
      saved.oc.copy(om.color); saved.oo = om.opacity; saved.dc.copy(dm.color); saved.do = dm.opacity;
      om.color.copy(P.ink); om.opacity = 0.4; dm.color.copy(P.ink2); dm.opacity = 0.6;
    } else {
      om.color.copy(saved.oc); om.opacity = saved.oo; dm.color.copy(saved.dc); dm.opacity = saved.do;
    }
  };
  const restyle = () => {
    if (alert) return;                          // tick() drives the alert pulse
    const m = outline.material;
    m.color.copy(selected ? P.accent : P.ink);
    m.opacity = selected ? 1 : hover ? 0.75 : 0.3;
    dashed.material.color.copy(selected ? P.accent : P.ink2);
    dashed.material.opacity = selected ? 1 : hover ? 0.85 : 0.6;
  };

  return {
    group,
    pickables,
    /** stats: LayerStats at the cursor (or undefined). frameDelta: cursor steps moved; |delta| === 1
     *  animates (play / live), anything else snaps. ctx: see header. */
    update(stats, frameDelta = 0, ctx = null) { update(stats, Math.abs(frameDelta) !== 1, ctx); },
    setSelected(on) { selected = !!on; restyle(); },
    setHover(on) { hover = !!on; restyle(); },
    /** kind: dead/saturated/vanishing_grad/exploding_grad/stalled/loss_spike, or null */
    setAlert(kind) {
      alert = kind || null;
      deadAlertTarget?.setDeadAlert(alert === 'dead');
      if (!alert) restyle();
    },
    unitAt(hit) { return unitAt(hit); },
    tick(dt, t) {
      for (let i = 0; i < ticks.length; i++) ticks[i](dt, t);
      if (alert) {
        const a = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t * 6.0));
        outline.material.color.copy(P.alert); outline.material.opacity = a;
        dashed.material.color.copy(P.alert); dashed.material.opacity = a;
      }
    },
    dispose() {
      disposeTree(group);
      for (const t of textures) t.dispose();
      labelTex.dispose();
    },
  };
}
