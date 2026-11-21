// Atlas: the neuron point cloud (spec §6). One THREE.Points over every censused neuron, drawn with a custom
// shader as opaque, depth-tested discs with a thin ink rim (MATLAB scatter3 look, no bloom), inside a
// MATLAB-style 3-D box (back-plane grids, box edges, ticks and u₁ u₂ u₃ axis labels in the KaTeX face).
//
//   colour      setMetric(): layer / cluster (categorical + marker shape once colours repeat), mean |a| and
//               gradient (viridis; gradient on log10), status (categorical + shape). census.js metricColors.
//   time        setStep(step) eases positions between censuses (aligned coordinates only); colours and
//               values always come from the nearest measured census; info() says whether it is
//               interpolated.
//   picking     id render target: the pick pass renders only the 1-px region under the pointer
//               (camera view offset) into an RGBA8 target with a depth buffer, so the nearest point wins
//               ties; 1-px readPixels, only when the pointer moves (or the view moves under it).
//   semantic    far  : additive Gaussian splats into a half-resolution half-float target, colour-mapped
//   zoom               with viridis, plus cluster descriptors at cluster centroids;
//               mid  : points;   near : points + `index` labels of the nearest neurons.
//
// Events (on(type, fn)): 'hover' and 'select' with {neuron, layer, index, k, x, y} (neuron = -1: none).
// Renders on demand: only when the camera, data, colours or size changed.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { tokens, themeEvents, viridis, withAlpha, UI_FONT, MATH_FONT } from './theme.js';
import { ticksWithin, fmtTick, fmtNum, drawMath, texHtml } from './charts.js';
import { metricColors, zoomLevel, decodeId, FLAG, METRICS, METRIC_LABEL } from './census.js';
import { escapeHtml } from './series.js';

const FOV = 30;
const PICK_MIN_PX = 7;          // CSS px: minimum pickable disc diameter (small points stay hoverable)
const SPLAT_PX = 7;             // half-res px: density kernel radius
const LABEL_CELL = 22;          // CSS px: label de-overlap grid

const hex3 = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);

const POINT_VS = /* glsl */`
  attribute vec3 aColor;
  attribute float aShape;
  attribute float aLayer;
  uniform float uSize;          // world diameter
  uniform float uScale;         // device px per world unit at view distance 1
  uniform vec2 uSizeRange;      // device px clamp (GL point-size range)
  uniform float uMinPx;         // pick pass: minimum diameter
  uniform sampler2D uMask;      // layer filter (r > 0.5 = shown)
  uniform float uLayers;
  uniform float uMaskOn;
  uniform vec2 uDepth;          // view depth range of the cloud (near, far) for the depth cue
  varying vec3 vColor;
  varying float vSize;
  varying float vFade;
  flat varying float vShape;
  flat varying float vShell;
  flat varying uint vId;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float shell = step(3.5, aShape);   // silent / constant on probe: placed on the outer shell by convention
    float px = clamp(uSize * uScale / max(-mv.z, 1e-3), uSizeRange.x, uSizeRange.y) * mix(1.0, 0.5, shell);
    px = max(px, uMinPx);
    if (uMaskOn > 0.5 && texture2D(uMask, vec2((aLayer + 0.5) / uLayers, 0.5)).r < 0.5) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0); px = 0.0;
    }
    gl_PointSize = px;
    vSize = px;
    vColor = aColor;
    vShape = aShape - 4.0 * shell;
    vShell = shell;
    vFade = clamp((-mv.z - uDepth.x) / max(uDepth.y - uDepth.x, 1e-3), 0.0, 1.0);
    vId = uint(gl_VertexID) + 1u;
  }`;

// signed distance (in units of the radius, < 0 inside) of marker shapes: disc, square, triangle, diamond
const SHAPE_GLSL = /* glsl */`
  float shapeDist(vec2 p, float s) {
    if (s < 0.5) return length(p) - 1.0;
    if (s < 1.5) return max(abs(p.x), abs(p.y)) - 0.80;
    if (s < 2.5) {                                   // equilateral triangle, circumradius 0.98
      vec2 q = p / 0.85;
      const float k = 1.7320508;
      q.x = abs(q.x) - 1.0; q.y = q.y + 1.0 / k;
      if (q.x + k * q.y > 0.0) q = vec2(q.x - k * q.y, -k * q.x - q.y) / 2.0;
      q.x -= clamp(q.x, -2.0, 0.0);
      return -length(q) * sign(q.y) * 0.85;
    }
    return abs(p.x) + abs(p.y) - 1.0;
  }`;

const POINT_FS = /* glsl */`
  uniform vec3 uInk;
  uniform float uRim;           // rim opacity
  uniform float uDpr;
  uniform float uCue;           // depth-cue strength
  uniform vec3 uBg;
  uniform float uShellFade;     // how far shell (silent / constant) neurons recede towards the background
  varying vec3 vColor;
  varying float vSize;
  varying float vFade;
  flat varying float vShape;
  flat varying float vShell;
  ${SHAPE_GLSL}
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    p.y = -p.y;
    float d = shapeDist(p, vShape);
    float px = 2.0 / max(vSize, 1.0);                  // one device pixel in radius units
    float alpha = clamp(0.5 - d / px, 0.0, 1.0);       // coverage (alpha-to-coverage edge AA)
    if (alpha <= 0.0) discard;
    float rimW = 1.0 * uDpr * px;                      // 1 CSS px rim
    float rim = smoothstep(-rimW - px, -rimW, d) * uRim * smoothstep(2.5 * uDpr, 6.0 * uDpr, vSize);
    vec3 c = mix(vColor, uBg, uCue * vFade);           // far points recede towards the background
    c = mix(c, uInk, rim * (1.0 - 0.6 * vShell));
    c = mix(c, uBg, uShellFade * vShell);
    gl_FragColor = vec4(c, alpha);
  }`;

const PICK_FS = /* glsl */`
  varying float vSize;
  flat varying float vShape;
  flat varying uint vId;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    if (dot(p, p) > 1.0) discard;
    gl_FragColor = vec4(float(vId & 255u), float((vId >> 8) & 255u), float((vId >> 16) & 255u), 255.0) / 255.0;
  }`;

const SPLAT_FS = /* glsl */`
  flat varying float vShell;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0 || vShell > 0.5) discard;           // density of responsive neurons (shell excluded)
    gl_FragColor = vec4(exp(-4.0 * r2), 0.0, 0.0, 1.0);
  }`;

const QUAD_VS = /* glsl */`
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const QUAD_FS = /* glsl */`
  uniform sampler2D tDensity;
  uniform sampler2D tRamp;
  uniform float uRef;
  varying vec2 vUv;
  void main() {
    float d = texture2D(tDensity, vUv).r;
    float v = 1.0 - exp(-d / uRef);
    if (v < 0.004) discard;
    vec3 c = texture2D(tRamp, vec2(0.02 + 0.96 * v, 0.5)).rgb;
    gl_FragColor = vec4(c, smoothstep(0.004, 0.12, v));
  }`;

const MARK_FS = /* glsl */`
  uniform float uDpr;
  varying vec3 vColor;
  varying float vSize;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    float px = 2.0 / max(vSize, 1.0);
    float w = 2.0 * uDpr * px;
    float ring = smoothstep(1.0, 1.0 - px, r) * smoothstep(1.0 - w - px, 1.0 - w, r);
    if (ring <= 0.01) discard;
    gl_FragColor = vec4(vColor, ring);
  }`;

export class Atlas {
  /** canvas: the WebGL canvas · store: CensusStore · theme: tokens (theme.js) */
  constructor(canvas, store, theme = tokens()) {
    this.canvas = canvas;
    this.store = store;
    this.theme = theme;
    this.metric = 'layer';
    this.mode = 'aligned';
    this.step = null;
    this.level = 'mid';
    this.view = null;              // frameAt result being shown
    this.colorK = null;            // census k + metric + theme the colours were built from
    this.layerFilter = null;
    this.hover = -1;
    this.selected = -1;
    this.highlights = [];
    this.active = true;
    this.stats = { pickMs: [], renders: 0 };
    this._fns = { hover: new Set(), select: new Set(), view: new Set() };
    this._dirty = true;
    this._overlayDirty = true;
    this._n = 0;
    this._w = 1; this._h = 1; this._dpr = 1;
    this._pointer = { x: 0, y: 0, inside: false, down: null, t: 0 };
    this._pickPending = false;
    this._pickedFrame = -1;
    this._frameNo = 0;

    const r = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.NoToneMapping;
    r.autoClear = true;
    this.renderer = r;
    const gl = r.getContext();
    this._ptRange = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE) ?? [1, 64];

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 2000);
    this.camera.position.set(1, 0.7, 1.25).normalize().multiplyScalar(60);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.1, rotateSpeed: 0.7, zoomSpeed: 1.0, panSpeed: 0.8 });
    this.controls.addEventListener('change', () => { this._dirty = true; this._overlayDirty = true; if (this._pointer.inside) this._pickPending = true; });

    // --- points -----------------------------------------------------------------------------
    this.geometry = new THREE.BufferGeometry();
    const mask = new THREE.DataTexture(new Uint8Array(4), 1, 1, THREE.RedFormat, THREE.UnsignedByteType);
    mask.needsUpdate = true;
    this._mask = mask;
    const common = {
      uSize: { value: 0.1 }, uScale: { value: 1000 }, uSizeRange: { value: new THREE.Vector2(1, 64) }, uMinPx: { value: 0 },
      uMask: { value: mask }, uLayers: { value: 1 }, uMaskOn: { value: 0 }, uDepth: { value: new THREE.Vector2(0, 1) },
    };
    this.uniforms = {
      ...common, uInk: { value: new THREE.Vector3() }, uBg: { value: new THREE.Vector3() }, uRim: { value: 0.5 }, uShellFade: { value: 0.5 },
      uDpr: { value: 1 }, uCue: { value: 0.3 },
    };
    this.pointMat = new THREE.ShaderMaterial({ vertexShader: POINT_VS, fragmentShader: POINT_FS, uniforms: this.uniforms, alphaToCoverage: true });
    this.points = new THREE.Points(this.geometry, this.pointMat);
    this.points.frustumCulled = false;
    this.points.renderOrder = 0;
    this.scene.add(this.points);

    // pick pass: same geometry and vertex shader, ids out, a minimum disc size
    this.pickUniforms = { ...common, uMinPx: { value: PICK_MIN_PX } };
    this.pickMat = new THREE.ShaderMaterial({ vertexShader: POINT_VS, fragmentShader: PICK_FS, uniforms: this.pickUniforms, blending: THREE.NoBlending });
    this.pickScene = new THREE.Scene();
    const pp = new THREE.Points(this.geometry, this.pickMat);
    pp.frustumCulled = false;
    this.pickScene.add(pp);
    this.pickTarget = new THREE.WebGLRenderTarget(1, 1, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat, depthBuffer: true });
    this._pickBuf = new Uint8Array(4);

    // density pass (far zoom): additive Gaussian splats into a half-resolution half-float target
    this.splatUniforms = { ...common, uSize: { value: 0 }, uMinPx: { value: SPLAT_PX * 2 } };
    this.splatMat = new THREE.ShaderMaterial({
      vertexShader: POINT_VS, fragmentShader: SPLAT_FS, uniforms: this.splatUniforms,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation,
      depthTest: false, depthWrite: false, transparent: true,
    });
    this.splatScene = new THREE.Scene();
    const sp = new THREE.Points(this.geometry, this.splatMat);
    sp.frustumCulled = false;
    this.splatScene.add(sp);
    this.densityTarget = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false });
    const ramp = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) { ramp.set(viridis(i / 255), 4 * i); ramp[4 * i + 3] = 255; }
    const rampTex = new THREE.DataTexture(ramp, 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
    rampTex.magFilter = THREE.LinearFilter; rampTex.minFilter = THREE.LinearFilter; rampTex.needsUpdate = true;
    this.quadMat = new THREE.ShaderMaterial({
      vertexShader: QUAD_VS, fragmentShader: QUAD_FS, depthTest: false, depthWrite: false,
      uniforms: { tDensity: { value: this.densityTarget.texture }, tRamp: { value: rampTex }, uRef: { value: 1 } },
      blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.quadMat);
    this.quad.frustumCulled = false;
    this.quad.renderOrder = -1;
    this.quad.visible = false;
    this.scene.add(this.quad);

    // hover / selection markers: rings drawn on top
    this.markGeom = new THREE.BufferGeometry();
    this.markGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    this.markGeom.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(6), 3));
    for (const name of ['aShape', 'aLayer']) this.markGeom.setAttribute(name, new THREE.BufferAttribute(new Float32Array(2), 1));
    this.markUniforms = { ...common, uSize: { value: 0.2 }, uMinPx: { value: 16 }, uMaskOn: { value: 0 }, uDpr: { value: 1 } };
    this.markMat = new THREE.ShaderMaterial({
      vertexShader: POINT_VS, fragmentShader: MARK_FS, uniforms: this.markUniforms,
      depthTest: false, depthWrite: false, transparent: true,
    });
    this.marks = new THREE.Points(this.markGeom, this.markMat);
    this.marks.frustumCulled = false;
    this.marks.renderOrder = 10;
    this.marks.visible = false;
    this.scene.add(this.marks);

    // --- box ----------------------------------------------------------------------------------
    this.box = new THREE.Group();
    this.scene.add(this.box);
    this.bundles = new THREE.Group();
    this.scene.add(this.bundles);
    this._bundleData = [];
    this._bundleThreshold = 0;
    this.trail = new THREE.Group();
    this.scene.add(this.trail);
    this.bounds = null;            // {min: [x, y, z], max, ticks: [[...], ...], step: [...]}
    this._planes = [];

    // --- DOM: 2-D overlay (ticks, axis labels, cluster and index labels), tooltip ----------------
    this.overlay = document.createElement('canvas');
    this.overlay.className = 'atlas-overlay';
    canvas.insertAdjacentElement('afterend', this.overlay);
    this.tip = document.createElement('div');
    this.tip.className = 'atlas-tip';
    document.body.appendChild(this.tip);

    this._listeners = [
      [canvas, 'pointermove', (e) => this._onMove(e)],
      [canvas, 'pointerdown', (e) => { this._pointer.down = { x: e.clientX, y: e.clientY }; }],
      [canvas, 'pointerup', (e) => this._onUp(e)],
      [canvas, 'pointerleave', () => { this._pointer.inside = false; this._setHover(-1, null); }],
      [store, 'load', () => { this._updateBounds(); if (this.step !== null) this.setStep(this.step); }],
      [themeEvents, 'theme', (e) => this.setTheme(e.detail)],
    ];
    for (const [t, type, fn] of this._listeners) t.addEventListener(type, fn);
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(canvas);

    this.setTheme(theme);
    this.resize();
    this._loop = this._loop.bind(this);
    r.setAnimationLoop(this._loop);
  }

  // ---------------------------------------------------------------------------------------------
  // public API
  // ---------------------------------------------------------------------------------------------

  on(type, fn) { this._fns[type]?.add(fn); return () => this._fns[type]?.delete(fn); }

  setMetric(name) { if (name !== this.metric) { this.metric = name; this.colorK = null; this._refresh(); } }

  /** Show only neurons of these layer indices (numbers into meta.layers) or ids; null = all. */
  setLayerFilter(ids) {
    this.layerFilter = ids ? new Set(ids) : null;
    this._applyMask();
    this._dirty = this._overlayDirty = true;
  }

  setMode(mode) {
    if (mode !== 'aligned' && mode !== 'raw') return;
    if (mode === this.mode) return;
    this.mode = mode;
    this._updateBounds();
    if (this.step !== null) this.setStep(this.step);
  }

  /** Show the census state at a (fractional) training step. */
  setStep(step) {
    this.step = step;
    const v = this.store.frameAt(step, this.mode);
    if (!v) return;
    this.view = v;
    const n = v.frame.n;
    if (n !== this._n) this._allocate(n);
    const pos = this.geometry.getAttribute('position');
    pos.array.set(v.pos);
    pos.needsUpdate = true;
    if (!this.bounds) this._updateBounds();
    this._refresh();
  }

  /** What is on screen: census k, measured / interpolated, steps, counts. */
  info() {
    const v = this.view;
    if (!v) return null;
    const E = this.store.entries;
    const stepOf = (k) => E.find((e) => e.k === k)?.step;
    return {
      step: this.step, k: v.nearest, measured: v.measured, interpolated: v.interpolated, pending: v.pending,
      from: { k: v.from, step: stepOf(v.from) }, to: { k: v.to, step: stepOf(v.to) }, t: v.t,
      n: v.frame.n, layers: v.frame.meta?.layers?.length ?? 0, censuses: E.length, mode: this.mode, level: this.level,
      diagnostics: v.frame.meta?.diagnostics ?? {},
    };
  }

  /** Legend of the current colouring (census.js metricColors legend). */
  legend() { return this._legend ?? null; }

  /** Neuron under CSS pixel (x, y) of the canvas, or -1. */
  pick(x, y) {
    if (!this._n || this.level === 'far' || !this.active) return -1;
    const dpr = this._dpr, W = this._w * dpr, H = this._h * dpr;
    const px = Math.floor(x * dpr), py = Math.floor(y * dpr);
    if (px < 0 || py < 0 || px >= W || py >= H) return -1;
    const r = this.renderer, cam = this.camera;
    cam.setViewOffset(W, H, px, py, 1, 1);
    r.setRenderTarget(this.pickTarget);
    r.setClearColor(0x000000, 0);
    r.clear();
    r.render(this.pickScene, cam);
    r.readRenderTargetPixels(this.pickTarget, 0, 0, 1, 1, this._pickBuf);
    r.setRenderTarget(null);
    r.setClearColor(this.theme.bg, 1);
    cam.clearViewOffset();
    const b = this._pickBuf;
    const id = decodeId(b[0], b[1], b[2], b[3]);
    return id < this._n ? id : -1;
  }

  /** Describe neuron i of the displayed census: {neuron, layer, index, k} (null for -1). */
  neuron(i) {
    const f = this.view?.frame;
    if (!f || i < 0 || i >= f.n) return null;
    const L = f.meta?.layers?.[f.layer[i]];
    return { neuron: i, layer: L?.id ?? String(f.layer[i]), layerIndex: f.layer[i], index: f.index[i], k: f.k,
      flags: f.flags[i], silent: !!(f.flags[i] & FLAG.SILENT) };
  }

  select(i) {
    this.setSelected(i);
    const d = this.neuron(i);
    this._emit('select', { ...(d ?? { neuron: -1 }), x: this._pointer.x, y: this._pointer.y });
  }

  /** Update the selected marker without emitting a user-selection event. */
  setSelected(i) {
    this.selected = Number.isInteger(i) && i >= 0 && i < this._n ? i : -1;
    this._updateMarks();
    this._updateTrail();
  }

  /** Temporary rows highlighted by image support or annotation pins. */
  setHighlights(rows = []) {
    this.highlights = [...new Set(rows.filter((i) => Number.isInteger(i) && i >= 0 && i < this._n))].slice(0, 2000);
    this._updateMarks();
  }

  /** Draw aggregate cluster-to-cluster edge-score bundles above a fractional threshold. */
  setBundles(bundles = [], threshold = 0) {
    this._bundleData = bundles;
    this._bundleThreshold = Math.max(0, Math.min(1, threshold));
    this._updateBundles();
  }

  /** Re-frame the camera on the whole box (keeps the viewing direction). */
  fit() {
    const b = this.bounds;
    if (!b) return;
    this._fitted = this._w > 1;
    const c = new THREE.Vector3(...b.centre);
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    this.controls.target.copy(c);
    // the closest distance at which all 8 box corners project inside the view (room for tick labels)
    const cam = this.camera, S = [0, 0, 0];
    let lo = 0.2 * this._fitDistance(), hi = 2 * this._fitDistance();
    for (let it = 0; it < 24; it++) {
      const d = (lo + hi) / 2;
      cam.position.copy(c).addScaledVector(dir, d);
      cam.lookAt(c);
      cam.updateMatrixWorld();
      let ok = true;
      for (let k = 0; k < 8 && ok; k++) {
        this._project(k & 1 ? b.max[0] : b.min[0], k & 2 ? b.max[1] : b.min[1], k & 4 ? b.max[2] : b.min[2], S);
        ok = S[2] < 1 && S[0] > 70 && S[0] < this._w - 70 && S[1] > 60 && S[1] < this._h - 50;
      }
      if (ok) hi = d; else lo = d;
    }
    this.camera.position.copy(c).addScaledVector(dir, hi);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this._dirty = this._overlayDirty = true;
  }

  /** Camera distance / fit distance (the semantic-zoom variable). */
  zoomRatio() { return this.camera.position.distanceTo(this.controls.target) / this._fitDistance(); }

  setActive(on) {
    this.active = on;
    this.renderer.setAnimationLoop(on ? this._loop : null);
    this.overlay.style.display = on ? '' : 'none';
    if (!on) this._setHover(-1, null);
    else {
      this.resize();
      if (!this._fitted) this.fit();
      this._dirty = this._overlayDirty = true;
    }
  }

  setTheme(theme) {
    this.theme = theme;
    this.renderer.setClearColor(theme.bg, 1);
    this.uniforms.uInk.value.set(...hex3(theme.ink));
    this.uniforms.uBg.value.set(...hex3(theme.bg));
    // dark field: a slightly stronger rim keeps neighbouring discs separate; depth cue fades towards bg
    this.uniforms.uRim.value = theme.name === 'dark' ? 0.55 : 0.42;
    this.uniforms.uCue.value = theme.name === 'dark' ? 0.45 : 0.32;
    this.colorK = null;
    this._buildBox();
    this._updateMarks();
    this._refresh();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    this._rect = rect;
    this._w = Math.round(rect.width); this._h = Math.round(rect.height);
    this._dpr = this.renderer.getPixelRatio();
    this.renderer.setSize(this._w, this._h, false);
    this.camera.aspect = this._w / this._h;
    this.camera.updateProjectionMatrix();
    const dpr = this._dpr;
    this.overlay.width = Math.round(this._w * dpr); this.overlay.height = Math.round(this._h * dpr);
    this.densityTarget.setSize(Math.max(1, Math.round(this._w * dpr / 2)), Math.max(1, Math.round(this._h * dpr / 2)));
    const scale = 0.5 * this._h * dpr / Math.tan(THREE.MathUtils.degToRad(FOV / 2));
    for (const u of [this.uniforms, this.pickUniforms, this.splatUniforms, this.markUniforms]) {
      u.uScale.value = scale;
      u.uSizeRange.value.set(Math.max(1, this._ptRange[0]), Math.min(this._ptRange[1], 20 * dpr));
    }
    this.uniforms.uDpr.value = dpr; this.markUniforms.uDpr.value = dpr;
    this.pickUniforms.uMinPx.value = PICK_MIN_PX * dpr;
    this.splatUniforms.uMinPx.value = SPLAT_PX * 2;      // half-res target: fixed kernel in target px
    this.markUniforms.uMinPx.value = 15 * dpr;
    this._dirty = this._overlayDirty = true;
  }

  dispose() {
    this.renderer.setAnimationLoop(null);
    for (const [t, type, fn] of this._listeners) t.removeEventListener(type, fn);
    this._ro.disconnect();
    this.controls.dispose();
    for (const m of [this.pointMat, this.pickMat, this.splatMat, this.quadMat, this.markMat]) m.dispose();
    for (const o of [...this.bundles.children]) { o.geometry.dispose(); o.material.dispose(); }
    for (const o of [...this.trail.children]) { o.geometry.dispose(); o.material.dispose(); }
    this.geometry.dispose(); this.markGeom.dispose();
    this.pickTarget.dispose(); this.densityTarget.dispose();
    this.overlay.remove(); this.tip.remove();
    this.renderer.dispose();
  }

  // ---------------------------------------------------------------------------------------------
  // data -> GPU
  // ---------------------------------------------------------------------------------------------

  _allocate(n) {
    this._n = n;
    const g = this.geometry;
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('aColor', new THREE.BufferAttribute(new Uint8Array(3 * n), 3, true));
    g.setAttribute('aShape', new THREE.BufferAttribute(new Uint8Array(n), 1));
    g.setAttribute('aLayer', new THREE.BufferAttribute(new Uint16Array(n), 1));
    g.setDrawRange(0, n);
    this.colorK = null;
    this._layerK = null;
  }

  /** Rebuild colours / layer ids when the measured census, metric or theme changed; then redraw. */
  _refresh() {
    const v = this.view;
    if (!v) return;
    const f = v.frame;
    const key = `${f.k}|${this.metric}|${this.theme.name}`;
    if (key !== this.colorK) {
      const g = this.geometry;
      const col = g.getAttribute('aColor'), sh = g.getAttribute('aShape');
      const res = metricColors(f, this.metric, this.theme, { rgb: col.array, shape: sh.array });
      const shp = sh.array, fl = f.flags, SHELL = FLAG.SILENT | FLAG.CONSTANT;
      for (let i = 0; i < f.n; i++) if (fl[i] & SHELL) shp[i] += 4;    // shader: small, receding, no density
      this.uniforms.uShellFade.value = this.metric === 'status' ? 0 : this.theme.name === 'dark' ? 0.6 : 0.55;
      col.needsUpdate = true; sh.needsUpdate = true;
      this._legend = res.legend;
      this.colorK = key;
      if (this._layerK !== f.k) {
        const la = g.getAttribute('aLayer');
        la.array.set(f.layer); la.needsUpdate = true;
        this._layerK = f.k;
        this._applyMask();
      }
      this._centroidsK = null;
    }
    this._centroidsAt = null;
    this._updateBundles();
    this._updateMarks();
    this._updateTrail();
    this._dirty = this._overlayDirty = true;
    this._emit('view', this.info());
  }

  _applyMask() {
    const f = this.view?.frame;
    const nl = Math.max(1, f?.meta?.layers?.length ?? 1);
    const on = !!this.layerFilter && !!f;
    if (on) {
      const ids = (f.meta?.layers ?? []).map((l) => l.id);
      const data = new Uint8Array(nl);
      for (let i = 0; i < nl; i++) data[i] = this.layerFilter.has(i) || this.layerFilter.has(ids[i]) ? 255 : 0;
      this._mask.dispose();
      this._mask = new THREE.DataTexture(data, nl, 1, THREE.RedFormat, THREE.UnsignedByteType);
      this._mask.needsUpdate = true;
    }
    for (const u of [this.uniforms, this.pickUniforms, this.splatUniforms]) {
      u.uMask.value = this._mask; u.uLayers.value = nl; u.uMaskOn.value = on ? 1 : 0;
    }
    this._dirty = true;
  }

  _shown(i) {
    if (!this.layerFilter) return true;
    const f = this.view.frame;
    return this.layerFilter.has(f.layer[i]) || this.layerFilter.has(f.meta?.layers?.[f.layer[i]]?.id);
  }

  /** Box extents: nice ticks around every loaded census in the current coordinate mode. */
  _updateBounds() {
    const key = this.mode === 'raw' ? 'pos_raw' : 'pos';
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const f of this.store.frames.values()) {
      const p = f[key];
      for (let i = 0; i < p.length; i += 3) {
        for (let a = 0; a < 3; a++) { const v = p[i + a]; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; }
      }
    }
    if (!Number.isFinite(lo[0])) return;
    const first = !this.bounds;
    // data axes u1 u2 u3 -> world x, z, y (u3 vertical); MATLAB 'axis tight' plus a 4 % margin
    const T = [0, 1, 2].map((a) => { const pad = 0.04 * (hi[a] - lo[a] || 1); return ticksWithin(lo[a] - pad, hi[a] + pad, 5); });
    const min = [T[0].lo, T[2].lo, T[1].lo], max = [T[0].hi, T[2].hi, T[1].hi];
    const ticks = [T[0].ticks, T[2].ticks, T[1].ticks], step = [T[0].step, T[2].step, T[1].step];
    const same = this.bounds && min.every((v, i) => v === this.bounds.min[i]) && max.every((v, i) => v === this.bounds.max[i]);
    if (same) return;
    this.bounds = { min, max, ticks, step, centre: min.map((v, i) => (v + max[i]) / 2) };
    // world point size from the mean neuron spacing (in the box volume)
    const n = this.store.latest?.n ?? this._n ?? 1;
    const vol = (max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2]);
    const spacing = Math.cbrt(vol / Math.max(1, n));
    const size = Math.min(0.9, Math.max(0.025, 0.42 * spacing));
    this.uniforms.uSize.value = size; this.pickUniforms.uSize.value = size; this.markUniforms.uSize.value = size * 1.9;
    this._buildBox();
    if (first) this.fit();
  }

  // ---------------------------------------------------------------------------------------------
  // box
  // ---------------------------------------------------------------------------------------------

  _buildBox() {
    for (const o of [...this.box.children]) { o.geometry.dispose(); o.material.dispose(); this.box.remove(o); }
    this._planes = [];
    const b = this.bounds;
    if (!b) return;
    const t = this.theme;
    const [x0, y0, z0] = b.min, [x1, y1, z1] = b.max;
    // back-plane grids: one per (axis, side); visibility follows the camera (MATLAB draws the far planes)
    const gridMat = new THREE.LineBasicMaterial({ color: t.grid });
    const mk = (axis, side) => {
      const v = [];
      const at = side ? b.max[axis] : b.min[axis];
      const others = [0, 1, 2].filter((a) => a !== axis);
      for (const [a, c] of [[others[0], others[1]], [others[1], others[0]]]) {
        for (const tv of b.ticks[a]) {
          const p = [0, 0, 0], q = [0, 0, 0];
          p[axis] = q[axis] = at; p[a] = q[a] = tv; p[c] = b.min[c]; q[c] = b.max[c];
          v.push(...p, ...q);
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
      const ls = new THREE.LineSegments(g, gridMat.clone());
      ls.renderOrder = -2;
      ls.userData = { axis, side };
      this.box.add(ls);
      this._planes.push(ls);
    };
    for (let a = 0; a < 3; a++) { mk(a, 0); mk(a, 1); }
    // the 12 box edges in ink at partial opacity
    const C = [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]];
    const E = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    const ev = [];
    for (const [i, j] of E) ev.push(...C[i], ...C[j]);
    const eg = new THREE.BufferGeometry();
    eg.setAttribute('position', new THREE.Float32BufferAttribute(ev, 3));
    const edges = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: t.ink, transparent: true, opacity: t.name === 'dark' ? 0.55 : 0.6 }));
    edges.renderOrder = 1;
    this.box.add(edges);
    this._syncPlanes();
    this._dirty = this._overlayDirty = true;
  }

  _syncPlanes() {
    const b = this.bounds;
    if (!b) return;
    const c = this.camera.position;
    const cam = [c.x, c.y, c.z];
    for (const p of this._planes) {
      const { axis, side } = p.userData;
      const mid = b.centre[axis];
      p.visible = side ? cam[axis] < mid : cam[axis] > mid;       // the plane on the far side
    }
  }

  _fitDistance() {
    const b = this.bounds;
    if (!b) return 60;
    const r = 0.5 * Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
    const half = THREE.MathUtils.degToRad(FOV / 2);
    const fitV = r / Math.sin(half);
    const fitH = r / Math.sin(Math.atan(Math.tan(half) * this.camera.aspect));
    return Math.max(fitV, fitH);
  }

  // ---------------------------------------------------------------------------------------------
  // interaction
  // ---------------------------------------------------------------------------------------------

  _emit(type, detail) {
    for (const fn of this._fns[type] ?? []) { try { fn(detail); } catch (err) { console.error('[neuralmap] atlas', type, err); } }
  }

  _onMove(e) {
    const r = this._rect ?? this.canvas.getBoundingClientRect();
    this._pointer.x = e.clientX - r.left; this._pointer.y = e.clientY - r.top;
    this._pointer.inside = true;
    this._pointer.t = e.timeStamp;
    if (e.buttons) { this._pickPending = false; return; }      // orbiting: no hover churn
    // one pick per displayed frame; a second move in the same frame is picked on the next one
    if (this._pickedFrame === this._frameNo) { this._pickPending = true; return; }
    this._doPick(e.timeStamp);
  }

  _doPick(t0) {
    this._pickedFrame = this._frameNo;
    this._pickPending = false;
    const i = this.pick(this._pointer.x, this._pointer.y);
    if (i !== this.hover) this._setHover(i, t0);
    if (t0 != null) {
      const s = this.stats.pickMs;
      s.push(performance.now() - t0);
      if (s.length > 1000) s.splice(0, s.length - 1000);
    }
  }

  _onUp(e) {
    const d = this._pointer.down;
    this._pointer.down = null;
    if (!d || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) return;     // a drag, not a click
    const r = this._rect;
    const i = this.pick(e.clientX - r.left, e.clientY - r.top);
    this.select(i === this.selected ? -1 : i);
  }

  _setHover(i, t0) {
    this.hover = i;
    this._updateMarks();
    const d = this.neuron(i);
    if (d) {
      this.tip.textContent = `${d.layer}:${d.index}`;
      const r = this._rect;
      this.tip.style.transform = `translate(${Math.round(r.left + this._pointer.x + 14)}px, ${Math.round(r.top + this._pointer.y + 12)}px)`;
      this.tip.classList.add('on');
    } else this.tip.classList.remove('on');
    this.canvas.style.cursor = d ? 'pointer' : '';
    this._emit('hover', { ...(d ?? { neuron: -1 }), x: this._pointer.x, y: this._pointer.y });
  }

  _updateMarks() {
    const needed = 2 + this.highlights.length;
    let pos = this.markGeom.getAttribute('position'), col = this.markGeom.getAttribute('aColor');
    if (pos.count < needed) {
      this.markGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * needed), 3));
      this.markGeom.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(3 * needed), 3));
      for (const name of ['aShape', 'aLayer']) this.markGeom.setAttribute(name, new THREE.BufferAttribute(new Float32Array(needed), 1));
      pos = this.markGeom.getAttribute('position'); col = this.markGeom.getAttribute('aColor');
    }
    const P = this.geometry.getAttribute('position');
    let count = 0;
    const marked = [[this.hover, this.theme.accent], [this.selected, this.theme.ink], ...this.highlights.map((i) => [i, this.theme.accent])];
    for (const [i, c] of marked) {
      if (i < 0 || !P || i >= this._n) continue;
      pos.array.set([P.array[3 * i], P.array[3 * i + 1], P.array[3 * i + 2]], 3 * count);
      col.array.set(hex3(c), 3 * count);
      count++;
    }
    pos.needsUpdate = col.needsUpdate = true;
    this.markGeom.setDrawRange(0, count);
    this.marks.visible = count > 0 && this.level !== 'far';
    this._dirty = true;
  }

  // ---------------------------------------------------------------------------------------------
  // frame
  // ---------------------------------------------------------------------------------------------

  _loop() {
    this._frameNo++;
    if (this.controls.update()) { this._dirty = true; this._overlayDirty = true; }
    if (this._pickPending && this._pointer.inside && !this._pointer.down) this._doPick(this._pointer.t);
    if (!this._dirty || !this._n) return;
    this._dirty = false;
    this.stats.renders++;

    const b = this.bounds;
    const dist = this.camera.position.distanceTo(this.controls.target);
    const level = zoomLevel(this.zoomRatio(), this.level);
    if (level !== this.level) {
      this.level = level;
      this._overlayDirty = true;
      if (level === 'far') this._setHover(-1, null);
      this._emit('view', this.info());
    }
    this._syncPlanes();
    if (b) {
      const r = 0.5 * Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
      const cd = this.camera.position.distanceTo(new THREE.Vector3(...b.centre));
      this.uniforms.uDepth.value.set(Math.max(0.01, cd - r * 0.75), cd + r * 0.75);
    }
    const far = level === 'far';
    this.points.visible = !far;
    this.quad.visible = far;
    this.marks.visible = !far && this.markGeom.drawRange.count > 0;

    const r = this.renderer;
    if (far) {
      // splat into the half-res float target; the composite quad maps density to viridis
      r.setRenderTarget(this.densityTarget);
      r.setClearColor(0x000000, 0);
      r.clear();
      r.render(this.splatScene, this.camera);
      r.setRenderTarget(null);
      r.setClearColor(this.theme.bg, 1);
      // reference density: the mean splat mass over the cloud's projected disc (half-res px)
      const halfH = this.densityTarget.height;
      const focal = 0.5 * halfH / Math.tan(THREE.MathUtils.degToRad(FOV / 2));
      const R = b ? 0.5 * Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]) * 0.62 : 10;
      const Rs = R * focal / Math.max(dist, 1e-3);
      const kernel = Math.PI * SPLAT_PX * SPLAT_PX / 4;
      this.quadMat.uniforms.uRef.value = Math.max(0.05, 1.6 * this._n * kernel / (Math.PI * Rs * Rs));
    }
    r.render(this.scene, this.camera);
    if (this._overlayDirty) { this._overlayDirty = false; this._drawOverlay(); }
  }

  // ---------------------------------------------------------------------------------------------
  // 2-D overlay: ticks, axis labels, cluster descriptors (far), index labels (near)
  // ---------------------------------------------------------------------------------------------

  _project(x, y, z, out) {
    const v = this._v ?? (this._v = new THREE.Vector3());
    v.set(x, y, z).project(this.camera);
    out[0] = (v.x * 0.5 + 0.5) * this._w; out[1] = (-v.y * 0.5 + 0.5) * this._h; out[2] = v.z;
    return out;
  }

  _drawOverlay() {
    const ctx = this.overlay.getContext('2d');
    const dpr = this._dpr;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.overlay.width, this.overlay.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!this.bounds) return;
    this._drawAxes(ctx);
    if (this.level === 'far') this._drawClusterLabels(ctx);
    else if (this.level === 'near') this._drawIndexLabels(ctx);
  }

  _drawAxes(ctx) {
    const b = this.bounds, t = this.theme;
    const c = this.camera.position, mid = b.centre;
    const [x0, y0, z0] = b.min, [x1, y1, z1] = b.max;
    const fx = c.x > mid[0] ? x1 : x0, fz = c.z > mid[2] ? z1 : z0;     // front corner (x, z)
    const bx = fx === x1 ? x0 : x1, bz = fz === z1 ? z0 : z1;
    const yb = c.y > mid[1] ? y0 : y1;                                  // tick edges on the floor (or ceiling from below)
    const P = [0, 0, 0], Q = [0, 0, 0];
    const centre = this._project(mid[0], mid[1], mid[2], [0, 0, 0]);
    // [axis index, edge from, edge to, label]
    const sideA = this._project(fx, yb, bz, [0, 0, 0]), sideB = this._project(bx, yb, fz, [0, 0, 0]);
    const vx = sideA[0] < sideB[0] ? [fx, bz] : [bx, fz];             // vertical axis on the left-hand corner
    const axes = [
      { a: 0, p: [x0, yb, fz], q: [x1, yb, fz], label: '$u_1$' },
      { a: 2, p: [fx, yb, z0], q: [fx, yb, z1], label: '$u_2$' },
      { a: 1, p: [vx[0], y0, vx[1]], q: [vx[0], y1, vx[1]], label: '$u_3$' },
    ];
    ctx.lineWidth = 1;
    ctx.textBaseline = 'middle';
    for (const ax of axes) {
      this._project(...ax.p, P); this._project(...ax.q, Q);
      if (P[2] > 1 || Q[2] > 1) continue;
      const mx = (P[0] + Q[0]) / 2, my = (P[1] + Q[1]) / 2;
      // outward = perpendicular to the edge, pointing away from the projected box centre
      let nx = -(Q[1] - P[1]), ny = Q[0] - P[0];
      const len = Math.hypot(nx, ny) || 1;
      nx /= len; ny /= len;
      if (nx * (mx - centre[0]) + ny * (my - centre[1]) < 0) { nx = -nx; ny = -ny; }
      if (Math.hypot(Q[0] - P[0], Q[1] - P[1]) < 40) continue;       // edge seen end-on: no ticks
      const ticks = b.ticks[ax.a], step = b.step[ax.a];
      ctx.font = `11px ${MATH_FONT}`;
      for (const tv of ticks) {
        const w = [...ax.p]; w[ax.a] = tv;
        const S = this._project(w[0], w[1], w[2], [0, 0, 0]);
        ctx.strokeStyle = t.ink;
        ctx.beginPath(); ctx.moveTo(S[0], S[1]); ctx.lineTo(S[0] + nx * 5, S[1] + ny * 5); ctx.stroke();
        const label = fmtTick(tv, step).replace(/^-/, '−');
        ctx.fillStyle = t.ink;
        ctx.textAlign = nx > 0.35 ? 'left' : nx < -0.35 ? 'right' : 'center';
        ctx.fillText(label, S[0] + nx * 11, S[1] + ny * 11);
      }
      const lx = mx + nx * 34, ly = my + ny * 30;
      drawMath(ctx, ax.label, lx, ly, { px: 15, align: 'center', color: t.ink });
    }
  }

  /** Per-cluster centroid of the displayed positions (cached per view). */
  _centroids() {
    if (this._centroidsAt === this.view && this._centroidData) return this._centroidData;
    const f = this.view.frame, pos = this.geometry.getAttribute('position').array;
    const sums = new Map();
    for (let i = 0; i < f.n; i++) {
      if (!this._shown(i)) continue;
      const c = f.cluster[i];
      let s = sums.get(c);
      if (!s) sums.set(c, (s = [0, 0, 0, 0]));
      s[0] += pos[3 * i]; s[1] += pos[3 * i + 1]; s[2] += pos[3 * i + 2]; s[3]++;
    }
    const meta = new Map((f.meta?.clusters ?? []).map((c) => [c.id, c]));
    this._centroidData = [...sums].map(([id, s]) => ({ id, n: s[3], x: s[0] / s[3], y: s[1] / s[3], z: s[2] / s[3], meta: meta.get(id) }))
      .sort((a, b) => b.n - a.n);
    this._centroidsAt = this.view;
    return this._centroidData;
  }

  _updateBundles() {
    for (const o of [...this.bundles.children]) { o.geometry.dispose(); o.material.dispose(); this.bundles.remove(o); }
    if (!this.view || !this._bundleData.length) return;
    const centres = new Map(this._centroids().map((c) => [c.id, c]));
    const max = Math.max(...this._bundleData.map((b) => b.sum), 0);
    const cut = max * this._bundleThreshold, positions = [];
    for (const b of this._bundleData.filter((x) => x.sum >= cut && x.sourceLayer !== x.targetLayer).slice(0, 120)) {
      const a = centres.get(b.sourceLayer), c = centres.get(b.targetLayer);
      if (a && c) positions.push(a.x, a.y, a.z, c.x, c.y, c.z);
    }
    if (!positions.length) return;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    const m = new THREE.LineBasicMaterial({ color: this.theme.accent, transparent: true, opacity: 0.42, depthWrite: false });
    const lines = new THREE.LineSegments(g, m); lines.renderOrder = 3;
    this.bundles.add(lines); this._dirty = true;
  }

  _updateTrail() {
    for (const o of [...this.trail.children]) { o.geometry.dispose(); o.material.dispose(); this.trail.remove(o); }
    const chosen = this.neuron(this.selected);
    if (!chosen || this.store.frames.size < 2) return;
    const key = this.mode === 'raw' ? 'pos_raw' : 'pos', positions = [];
    for (const entry of this.store.entries) {
      const f = this.store.frames.get(entry.k); if (!f) continue;
      const li = (f.meta?.layers ?? []).findIndex((l) => l.id === chosen.layer); if (li < 0) continue;
      let row = -1, off = f.meta.layers[li].offset;
      if (Number.isInteger(off) && f.layer[off + chosen.index] === li && f.index[off + chosen.index] === chosen.index) row = off + chosen.index;
      else for (let i = 0; i < f.n; i++) if (f.layer[i] === li && f.index[i] === chosen.index) { row = i; break; }
      if (row >= 0) positions.push(f[key][3 * row], f[key][3 * row + 1], f[key][3 * row + 2]);
    }
    if (positions.length < 6) return;
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    const line = new THREE.Line(g, new THREE.LineBasicMaterial({ color: this.theme.accent, transparent: true, opacity: .8, depthTest: false }));
    line.renderOrder = 9; this.trail.add(line); this._dirty = true;
  }

  /** Cluster ids + the first descriptor clause at the centroids, largest clusters first, non-overlapping. */
  _drawClusterLabels(ctx) {
    const t = this.theme, S = [0, 0, 0];
    const placed = [];
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.lineJoin = 'round';
    let drawn = 0;
    for (const c of this._centroids()) {
      if (drawn >= 14) break;
      this._project(c.x, c.y, c.z, S);
      if (S[2] > 1) continue;
      const title = `C${c.id}`;
      const desc = (c.meta?.descriptor ?? `${c.n} neurons`).split(' · ')[0];
      ctx.font = `400 11px ${UI_FONT}`;
      const w = Math.max(ctx.measureText(desc).width, 30) + 10, h = 28;
      const x = S[0] + 5, y = S[1] - h / 2;
      if (x < 0 || y < 0 || x + w > this._w || y + h > this._h) continue;
      if (placed.some((p) => x < p.x + p.w && p.x < x + w && y < p.y + p.h && p.y < y + h)) continue;
      placed.push({ x: x - 8, y, w: w + 8, h });
      drawn++;
      ctx.fillStyle = t.ink;
      ctx.beginPath(); ctx.arc(S[0], S[1], 2.2, 0, Math.PI * 2); ctx.fill();
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = withAlpha(t.bg, 0.9);
      ctx.font = `600 12px ${UI_FONT}`;
      ctx.strokeText(title, x + 4, S[1] - 7); ctx.fillText(title, x + 4, S[1] - 7);
      ctx.font = `400 11px ${UI_FONT}`;
      ctx.fillStyle = t.ink2;
      ctx.strokeText(desc, x + 4, S[1] + 7); ctx.fillText(desc, x + 4, S[1] + 7);
    }
  }

  /** `index` labels for the neurons nearest the camera that are on screen (non-overlapping). */
  _drawIndexLabels(ctx) {
    const f = this.view.frame, pos = this.geometry.getAttribute('position').array, n = f.n;
    this.camera.updateMatrixWorld();
    const m = new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse).elements;
    const W = this._w, H = this._h;
    const K = 400, BINS = 64;
    const depth = this._depthBuf?.length === n ? this._depthBuf : (this._depthBuf = new Float32Array(n));
    let dmin = Infinity, dmax = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      depth[i] = -1;
      if (w <= 0.05 || !this._shown(i)) continue;
      const sx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w, sy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
      if (sx < -0.95 || sx > 0.95 || sy < -0.95 || sy > 0.95) continue;
      depth[i] = w;
      if (w < dmin) dmin = w; if (w > dmax) dmax = w;
    }
    if (!(dmax >= dmin)) return;
    const hist = new Uint32Array(BINS), span = (dmax - dmin) || 1;
    for (let i = 0; i < n; i++) if (depth[i] > 0) hist[Math.min(BINS - 1, ((depth[i] - dmin) / span * BINS) | 0)]++;
    let cut = BINS - 1, acc = 0;
    for (let k = 0; k < BINS; k++) { acc += hist[k]; if (acc >= K) { cut = k; break; } }
    const lim = dmin + (cut + 1) / BINS * span;
    const cand = [];
    for (let i = 0; i < n; i++) if (depth[i] > 0 && depth[i] <= lim) cand.push(i);
    cand.sort((a, b) => depth[a] - depth[b]);
    const grid = new Set(), S = [0, 0, 0];
    const t = this.theme;
    ctx.font = `11px ${MATH_FONT}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    let drawn = 0;
    for (const i of cand) {
      if (drawn >= 90) break;
      this._project(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], S);
      const gx = Math.floor(S[0] / (LABEL_CELL * 2)), gy = Math.floor(S[1] / LABEL_CELL);
      const k = `${gx},${gy}`;
      if (grid.has(k)) continue;
      grid.add(k);
      const label = String(f.index[i]);
      const x = S[0] + 6, y = S[1] - 6;
      if (x + 30 > W || y < 6 || y > H - 6) continue;
      ctx.lineWidth = 3;
      ctx.strokeStyle = withAlpha(t.bg, 0.85);
      ctx.strokeText(label, x, y);
      ctx.fillStyle = t.ink;
      ctx.fillText(label, x, y);
      drawn++;
    }
  }
}

// ------------------------------------------------------------------------------------------------
// controls + legend (top right) and census readout (bottom right)
// ------------------------------------------------------------------------------------------------

const SHAPE_SVG = [
  '<circle cx="6" cy="6" r="4.6"/>',
  '<rect x="1.8" y="1.8" width="8.4" height="8.4"/>',
  '<polygon points="6,1.2 10.9,9.6 1.1,9.6"/>',
  '<polygon points="6,0.8 11.2,6 6,11.2 0.8,6"/>',
];
const swatch = (color, shape = 0) =>
  `<svg class="sw" viewBox="0 0 12 12" aria-hidden="true"><g fill="${color}" stroke="var(--ink)" stroke-opacity="0.45" stroke-width="0.8">${SHAPE_SVG[shape % 4]}</g></svg>`;
const LEVEL_NAME = { far: 'overview · density', mid: 'points', near: 'detail · indices' };

/** Mount the metric selector, aligned/raw toggle and legend (panel) and the census readout (info). */
export function mountAtlasPanel(panel, info, atlas) {
  panel.classList.add('atlas-panel');
  panel.innerHTML = `
    <div class="ap-sec">Colour</div>
    <div class="seg metric" role="radiogroup" aria-label="colour by">${METRICS.map((m) =>
      `<button type="button" role="radio" data-metric="${m}">${texHtml(METRIC_LABEL[m].replace(' (probe)', ''))}</button>`).join('')}</div>
    <div class="ap-sec">Coordinates</div>
    <div class="seg mode" role="radiogroup" aria-label="coordinates">
      <button type="button" role="radio" data-mode="aligned" title="aligned to the previous census (trimmed Procrustes)">Aligned</button>
      <button type="button" role="radio" data-mode="raw" title="each census's own layout; never interpolated">Raw</button>
    </div>
    <div class="ap-sec ap-leg-t"></div>
    <div class="ap-legend"></div>`;
  const q = (s) => panel.querySelector(s);
  panel.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.metric) atlas.setMetric(b.dataset.metric);
    if (b.dataset.mode) atlas.setMode(b.dataset.mode);
    render();
  });
  info.classList.add('atlas-info');

  let legendKey = '';
  const render = () => {
    for (const b of panel.querySelectorAll('[data-metric]')) b.setAttribute('aria-checked', String(b.dataset.metric === atlas.metric));
    for (const b of panel.querySelectorAll('[data-mode]')) b.setAttribute('aria-checked', String(b.dataset.mode === atlas.mode));
    const L = atlas.legend();
    const key = JSON.stringify(L) + atlas.theme.name;
    if (L && key !== legendKey) {
      legendKey = key;
      q('.ap-leg-t').innerHTML = texHtml(METRIC_LABEL[atlas.metric]);
      if (L.kind === 'categorical') {
        q('.ap-legend').innerHTML = `<ul class="cat">${L.items.map((it) =>
          `<li>${swatch(it.color, it.shape)}<span class="lab">${escapeHtml(it.label)}</span>${it.count !== undefined ? `<span class="ct num">${it.count.toLocaleString('en-US')}</span>` : ''}</li>`).join('')}</ul>`;
      } else {
        const lo = L.log ? fmtNum(L.lo, 2) : '0', hi = fmtNum(L.hi, 3);
        q('.ap-legend').innerHTML = `
          <div class="ramp"></div>
          <div class="ramp-lab num"><span>${lo}</span><span>${L.log ? 'log scale' : 'linear'}</span><span>${hi}</span></div>
          <div class="none">${swatch(L.none)}<span>${L.log ? '0 or not recorded' : 'not recorded'}</span></div>`;
      }
    }
    const v = atlas.info();
    if (!v) { info.innerHTML = ''; return; }
    const state = v.interpolated
      ? `<span class="interp">interpolated</span> census ${v.from.k} → ${v.to.k} · step ${v.from.step} → ${v.to.step}`
      : v.measured !== null ? `<span class="meas">measured</span> census ${v.k} · step ${v.from.step}`
        : `nearest census ${v.k} · step ${v.from.step}${v.pending ? ' · loading' : ''}`;
    const tw = v.diagnostics?.trustworthiness;
    info.innerHTML = `
      <div class="ai-state">${state}</div>
      <div class="ai-sub num">${v.n.toLocaleString('en-US')} neurons · ${v.layers} layers · ${v.censuses} censuses${Number.isFinite(tw) ? ` · trustworthiness ${tw.toFixed(3)}` : ''}</div>
      <div class="ai-sub">${v.mode === 'raw' ? 'raw layout' : 'aligned layout'} · ${LEVEL_NAME[v.level]} · probe-conditioned</div>`;
  };
  let raf = 0;
  const schedule = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; render(); }); };
  atlas.on('view', schedule);
  themeEvents.addEventListener('theme', schedule);
  render();
  return { render: schedule };
}
