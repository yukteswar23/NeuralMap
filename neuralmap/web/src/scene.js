// AtlasScene: the isometric instrument. Owns renderer, cameras, post-processing, picking and the
// picture-in-picture focus view. Layer visuals are supplied from outside via addLayerObject().

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { Pass } from 'three/addons/postprocessing/Pass.js';
import { C, CSS, FONT } from './theme.js';

const ISO_DIR = new THREE.Vector3(1, 0.82, 1).normalize();
const CAM_DIST = 400;
// Bloom only above the ramp's ice-white stop (luminance ~0.5): the deep-blue -> blue part of the unit
// ramp stays crisp and readable, the high activations (ice -> yellow) and the particles glow. A low
// threshold summed the glow of hundreds of dense pillars to white and erased the colour encoding.
// Per-mip weights (finest -> coarsest) with radius 0: the coarse mips are what spread a coloured fog
// over the black field around bright layers, so they are almost off and the glow stays on the pillar.
const BLOOM = { strength: 0.75, radius: 0, threshold: 0.5, factors: [1.0, 0.7, 0.35, 0.1, 0.02] };
// The PiP magnifies one layer to fill its viewport, so the same bloom would wash its background; use a
// tighter, weaker glow there so the field stays black.
const PIP_BLOOM = { strength: 0.4, radius: 0, threshold: 0.6, factors: [1.0, 0.6, 0.2, 0.05, 0.0] };
// Horizontal room (CSS px) kept beside the fitted tower: layer labels and notes hang off its left side,
// the depth ruler off its right. The view is shifted so the tower sits centred between the two. On a
// narrow canvas (inspector open on a small screen) the margins shrink with it.
const FIT_MARGIN = { left: 210, right: 90, maxFrac: 0.4 };
const LABEL_PX = 9;           // on-screen height (CSS px) of ruler label sprites, independent of zoom
const PIP_FRACTION = 0.3;     // PiP width as a fraction of the viewport width
const PIP_ASPECT = 4 / 3;
const PIP_BG = C.bg;
export const LABEL_LAYER = 1;     // text sprites live on this camera layer and are drawn after bloom

/** Draws only LABEL_LAYER objects on top of the bloomed image, so text stays crisp (no glow). */
class LabelPass extends Pass {
  constructor(scene, camera) {
    super();
    this.scene = scene;
    this.camera = camera;
    this.needsSwap = false;
  }
  render(renderer, writeBuffer, readBuffer) {
    const auto = renderer.autoClear;
    const mask = this.camera.layers.mask;
    renderer.autoClear = false;
    this.camera.layers.set(LABEL_LAYER);
    renderer.setRenderTarget(this.renderToScreen ? null : readBuffer);
    renderer.render(this.scene, this.camera);
    this.camera.layers.mask = mask;
    renderer.autoClear = auto;
  }
}

const easeInOut = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

/**
 * Crisp monospace text as a camera-facing sprite.
 * `height` = initial world height of the whole sprite quad (texture incl. padding), not of the glyphs.
 * `sprite.userData.capRatio` = quad height / cap height, so a caller wanting glyph cap height H sets
 * scale.y = H * capRatio (AtlasScene does this for zoom-independent labels).
 */
export function textSprite(text, { color = CSS.dim, height = 0.5, weight = 400, align = 'center' } = {}) {
  const px = 64;
  const pad = Math.round(px * 0.3);           // room for bold overhang, ascenders and descenders
  const font = `${weight} ${px}px ${FONT}`;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  ctx.font = font;
  const m = ctx.measureText(text);
  const inkW = Math.max(m.width, (m.actualBoundingBoxLeft ?? 0) + (m.actualBoundingBoxRight ?? m.width));
  canvas.width = Math.ceil(inkW) + 2 * pad;
  canvas.height = Math.round(px * 1.6);
  ctx.font = font;                            // resizing the canvas resets the context state
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, pad + (m.actualBoundingBoxLeft ?? 0), canvas.height / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
  const s = new THREE.Sprite(mat);
  s.scale.set(height * (canvas.width / canvas.height), height, 1);
  s.center.set(align === 'left' ? 0 : align === 'right' ? 1 : 0.5, 0.5);
  s.renderOrder = 10;
  s.userData.capRatio = canvas.height / (px * 0.72);   // sprite height per unit of cap height
  return s;
}

export class AtlasScene {
  constructor(canvas, store) {
    this.canvas = canvas;
    this.store = store;
    this.layout = null;
    this.layers = new Map();          // id -> {object, pickables, unitAt, dispose}
    this._labels = [];                // constant-screen-size sprites: {sprite, aspect, px}
    this._labelKey = '';
    this._tipKey = null;
    this._hidden = [];                // scratch for PiP isolation (no per-frame allocation)
    this._w = 1; this._h = 1;         // cached viewport size (CSS px), updated in resize()
    this._rect = { left: 0, top: 0 };
    this._pip = { x: 0, y: 0, w: 1, h: 1 };
    this._pickables = [];
    this._ticks = new Set();
    this._hoverFns = new Set();
    this._tween = null;
    this._pointer = { ndc: new THREE.Vector2(), dirty: false, inside: false, x: 0, y: 0, down: null };
    this.pipInsets = { right: 16, bottom: 16 };   // CSS px; later panels may push the PiP inwards
    this.pipEnabled = true;

    // renderer ---------------------------------------------------------------------------------
    const r = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.setClearColor(C.bg, 1);
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.NoToneMapping;      // keep the primaries pure
    this.renderer = r;

    // scene graph ------------------------------------------------------------------------------
    this.scene = new THREE.Scene();
    this.scene.background = null;             // black clear colour, no fog
    this.world = new THREE.Group();           // layer objects (glyphs)
    this.world.name = 'world';
    this.fx = new THREE.Group();              // signal flow, particles (hidden in the PiP)
    this.fx.name = 'fx';
    this.stage = new THREE.Group();           // floor grid, depth ruler (hidden in the PiP)
    this.stage.name = 'stage';
    this.scene.add(this.stage, this.world, this.fx);

    this.scene.add(new THREE.HemisphereLight(0xdfe6ff, 0x05060a, 0.25));
    const key = new THREE.DirectionalLight(0xffffff, 0.45);
    key.position.set(6, 10, 3);
    const rim = new THREE.DirectionalLight(0x6f80ff, 0.3);
    rim.position.set(-8, 2, -6);
    this.scene.add(key, rim);

    // cameras ----------------------------------------------------------------------------------
    this.camera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 4000);
    this.camera.position.copy(ISO_DIR).multiplyScalar(CAM_DIST);
    this.camera.lookAt(0, 0, 0);
    this._viewHalf = 20;

    this.pipCamera = new THREE.OrthographicCamera(-5, 5, 5, -5, 0.1, 4000);
    this._pipTarget = new THREE.Vector3();
    this._pipHalf = 5;

    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, {
      enableDamping: true, dampingFactor: 0.08, screenSpacePanning: true,
      zoomSpeed: 1.1, rotateSpeed: 0.6, minZoom: 0.25, maxZoom: 12,
      maxPolarAngle: Math.PI * 0.49,
    });
    this.controls.addEventListener('start', () => { this._tween = null; });

    // post-processing --------------------------------------------------------------------------
    this.composer = this._makeComposer(this.camera, null, BLOOM);
    this.pipComposer = this._makeComposer(this.pipCamera, PIP_BG, PIP_BLOOM);

    // DOM overlays -----------------------------------------------------------------------------
    this._buildOverlays();

    // events -----------------------------------------------------------------------------------
    this._listeners = [
      [store, 'graph', () => this._syncPipLabel()],
      [canvas, 'pointerdown', (e) => this._onPointerDown(e)],
      [canvas, 'pointerup', (e) => this._onPointerUp(e)],
      [canvas, 'pointermove', (e) => this._onPointerMove(e)],
      [canvas, 'pointerleave', () => { this._pointer.inside = false; this._pointer.dirty = true; }],
      [canvas, 'dblclick', () => { if (this.store.selection.layer) this.focus(this.store.selection.layer); }],
      [store, 'select', () => this._syncPipLabel()],
    ];
    for (const [t, type, fn] of this._listeners) t.addEventListener(type, fn);
    // the canvas can be resized by panels (inspector/timeline), not only by the window
    if (typeof ResizeObserver !== 'undefined') {
      this._ro = new ResizeObserver(() => this.resize());
      this._ro.observe(canvas);
    } else {
      this._listeners.push([window, 'resize', () => this.resize()]);
      window.addEventListener('resize', this._listeners.at(-1)[2]);
    }
    // the object under a stationary pointer changes when the camera moves: re-pick on the next frame
    this.controls.addEventListener('change', () => { if (this._pointer.inside) this._pointer.dirty = true; });

    this.raycaster = new THREE.Raycaster();
    this.timer = new THREE.Timer();
    this.resize();
    this._loop = this._loop.bind(this);
    this.renderer.setAnimationLoop(this._loop);
  }

  _makeComposer(camera, clearColor, b) {
    const composer = new EffectComposer(this.renderer);
    const pass = new RenderPass(this.scene, camera);
    if (clearColor !== null) { pass.clearColor = new THREE.Color(clearColor); pass.clearAlpha = 1; }
    composer.addPass(pass);
    const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), b.strength, b.radius, b.threshold);
    if (b.factors) bloom.compositeMaterial.uniforms.bloomFactors.value = b.factors;
    composer.addPass(bloom);
    if (camera === this.camera) composer.addPass(new LabelPass(this.scene, camera));   // no labels in the PiP
    composer.addPass(new OutputPass());
    composer.bloom = bloom;
    return composer;
  }

  // ---------------------------------------------------------------------------------------------
  // public API
  // ---------------------------------------------------------------------------------------------

  /**
   * Install the tower layout: builds floor grid + depth ruler. The camera is re-framed only when
   * `refit` (default: only for the first layout), so a re-sent graph never yanks the view.
   */
  setLayout(layout, { refit = !this.layout } = {}) {
    this.layout = layout;
    this._buildStage();
    if (refit) this.fit();
    this._syncPipLabel();
  }

  /**
   * Register the visual for a layer. pickables are raycast; unitAt(hit) -> unit index | null.
   * Disposal contract (removeLayerObject / clearLayers / dispose): if `dispose` is given, or the object
   * has `userData.dispose`, that function is called and owns freeing GPU resources (use it when
   * geometries/materials are shared). Otherwise every geometry, material and texture under the object
   * is disposed.
   */
  addLayerObject(id, object3d, pickables = [], unitAt = null, dispose = null) {
    this.removeLayerObject(id);
    const box = this.layout?.get(id);
    if (box && object3d.position.lengthSq() === 0) object3d.position.set(box.x, box.y, box.z);
    object3d.userData.layerId = id;
    for (const p of pickables) p.userData.layerId = id;
    this.world.add(object3d);
    // sprites flagged userData.screenPx keep a constant on-screen size (and are hidden in the PiP)
    const labels = [];
    object3d.traverse((o) => {
      if (o.isSprite && o.userData.screenPx) {
        o.layers.set(LABEL_LAYER);
        labels.push(o);
        this._labels.push({ sprite: o, aspect: o.userData.aspect ?? o.scale.x / o.scale.y, px: o.userData.screenPx, layer: id });
      }
    });
    this._labelKey = '';
    this.layers.set(id, { object: object3d, pickables, unitAt, dispose, labels });
    this._rebuildPickables();
  }

  removeLayerObject(id) {
    const e = this.layers.get(id);
    if (!e) return;
    this.world.remove(e.object);
    this.layers.delete(id);
    if (e.labels.length) this._labels = this._labels.filter((l) => l.layer !== id);
    const custom = e.dispose ?? e.object.userData.dispose;
    if (typeof custom === 'function') custom(); else disposeTree(e.object);
    this._rebuildPickables();
  }

  clearLayers() {
    for (const id of [...this.layers.keys()]) this.removeLayerObject(id);
  }

  /** fn(dt, t) every animation frame. Returns an unsubscribe function. */
  onTick(fn) { this._ticks.add(fn); return () => this._ticks.delete(fn); }

  /** fn({layer, unit} | null) when the hovered layer changes. */
  onHover(fn) { this._hoverFns.add(fn); return () => this._hoverFns.delete(fn); }

  /** Smoothly bring a layer to the centre of the main view. */
  focus(id, { duration = 0.7 } = {}) {
    const b = this.layout?.get(id);
    if (!b) return;
    const to = new THREE.Vector3(b.x, b.y, b.z);
    this._tween = {
      t: 0, duration,
      fromTarget: this.controls.target.clone(), toTarget: to,
      offset: this.camera.position.clone().sub(this.controls.target),
      fromZoom: this.camera.zoom, toZoom: Math.max(this.camera.zoom, 1.6),
    };
  }

  /** Frame the whole tower in the isometric view. */
  fit() {
    const bounds = this.layout?.bounds;
    if (!bounds) return;
    const min = new THREE.Vector3(bounds.min.x, bounds.min.y - 2.5, bounds.min.z);   // include floor
    const max = new THREE.Vector3(bounds.max.x, bounds.max.y, bounds.max.z);
    const centre = min.clone().add(max).multiplyScalar(0.5);
    this.controls.target.copy(centre);
    this.camera.position.copy(centre).addScaledVector(ISO_DIR, CAM_DIST);
    this.camera.lookAt(centre);
    this.camera.updateMatrixWorld(true);
    this._fitExt = this._extents(this.camera, min, max, centre);
    this._fitHalf();
    this.camera.zoom = 1;
    this._applyFrustum();
    this.controls.update();
  }

  /** Base frustum half-height that shows the fitted tower (+ label / ruler margins) in the current
   *  canvas. Re-run on every resize, so opening the inspector (a narrower canvas) zooms the tower out to
   *  fit instead of clipping it; the user's own zoom (camera.zoom) and pan are kept on top of it. */
  _fitHalf() {
    if (!this._fitExt) return;
    const { ex, ey } = this._fitExt;
    const w = this._w, h = this._h;
    const k = Math.min(1, (FIT_MARGIN.maxFrac * w) / (FIT_MARGIN.left + FIT_MARGIN.right));
    const left = FIT_MARGIN.left * k, right = FIT_MARGIN.right * k;
    const usable = w - left - right;
    this._viewHalf = Math.max(ey * 1.12, (ex * 1.04 * h) / usable);   // 2ex world units in `usable` px
    // frustum shift (world units) that moves the tower right by (left - right) / 2 px at zoom 1
    const wpp = (2 * this._viewHalf) / h;
    this._shiftX = ((left - right) / 2) * wpp;
  }

  /** Re-measure the canvas. The only place that reads layout from the DOM; everything else uses the cache. */
  resize() {
    const rect = this.canvas.getBoundingClientRect();
    this._rect = { left: rect.left, top: rect.top };
    this._w = Math.max(1, Math.round(rect.width) || window.innerWidth);
    this._h = Math.max(1, Math.round(rect.height) || window.innerHeight);
    const w = this._w, h = this._h;
    this.renderer.setSize(w, h, false);
    const pr = this.renderer.getPixelRatio();
    this.composer.setPixelRatio(pr);
    this.composer.setSize(w, h);
    const pw = Math.round(w * PIP_FRACTION);
    const ph = Math.round(Math.min(pw / PIP_ASPECT, h * 0.45));
    this._pip = { x: w - pw - this.pipInsets.right, y: this.pipInsets.bottom, w: pw, h: ph };
    this.pipComposer.setPixelRatio(pr);
    this.pipComposer.setSize(pw, ph);
    this._fitHalf();
    this._applyFrustum();
    this._layoutPipFrame();
    this._labelKey = '';
    if (this._pointer.inside) this._pointer.dirty = true;   // what is under the pointer moved: re-pick
  }

  /** PiP viewport in CSS pixels, origin bottom-left (WebGL convention). Cached; treat as read-only. */
  pipRect() { return this._pip; }

  setPipInsets({ right = this.pipInsets.right, bottom = this.pipInsets.bottom } = {}) {
    this.pipInsets = { right, bottom };
    this.resize();
  }

  /** Tear everything down: loop, listeners, layer objects, stage, fx, post-processing, DOM overlays, GL. */
  dispose() {
    this.renderer.setAnimationLoop(null);
    for (const [t, type, fn] of this._listeners) t.removeEventListener(type, fn);
    this._ro?.disconnect();
    this._ticks.clear();
    this._hoverFns.clear();
    this.clearLayers();
    for (const g of [this.stage, this.fx]) { disposeTree(g); g.clear(); }
    this._labels = [];
    this.controls.dispose();
    for (const c of [this.composer, this.pipComposer]) {
      for (const pass of c.passes) pass.dispose?.();
      c.dispose();
    }
    this._pipEl?.remove();
    this._tipEl?.remove();
    this.renderer.dispose();
  }

  // ---------------------------------------------------------------------------------------------
  // internals
  // ---------------------------------------------------------------------------------------------

  _applyFrustum() {
    const a = this._w / this._h;
    const v = this._viewHalf;
    const sx = this._shiftX ?? 0;
    Object.assign(this.camera, { left: -v * a - sx, right: v * a - sx, top: v, bottom: -v });
    this.camera.updateProjectionMatrix();
  }

  _extents(camera, min, max, centre) {
    camera.updateMatrixWorld(true);
    const inv = camera.matrixWorldInverse;
    const c = centre.clone().applyMatrix4(inv);
    let ex = 0, ey = 0;
    for (let i = 0; i < 8; i++) {
      const p = new THREE.Vector3(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z).applyMatrix4(inv);
      ex = Math.max(ex, Math.abs(p.x - c.x));
      ey = Math.max(ey, Math.abs(p.y - c.y));
    }
    return { ex, ey };
  }

  _rebuildPickables() {
    this._pickables = [];
    for (const e of this.layers.values()) this._pickables.push(...e.pickables);
  }

  /** Floor grid with radial falloff, registration cross, and a depth ruler beside the tower. */
  _buildStage() {
    disposeTree(this.stage);
    this.stage.clear();
    this._labels = this._labels.filter((l) => l.layer !== null);   // keep glyph labels
    this._labelKey = '';
    const L = this.layout;
    const { bounds } = L;
    const floorY = bounds.min.y - 1.5;

    // grid: grey lines, opacity .15, fading towards the rim
    const half = Math.ceil(bounds.maxW / 2 + 9);
    const pos = [], col = [];
    const grey = new THREE.Color(C.grey), white = new THREE.Color(C.white);
    const seg = (x0, z0, x1, z1, major) => {
      const steps = 24;
      for (let s = 0; s < steps; s++) {
        const a = s / steps, b = (s + 1) / steps;
        const p0 = [x0 + (x1 - x0) * a, z0 + (z1 - z0) * a];
        const p1 = [x0 + (x1 - x0) * b, z0 + (z1 - z0) * b];
        for (const [x, z] of [p0, p1]) {
          const r = Math.hypot(x, z) / half;
          const f = Math.max(0, 1 - r * r) * (major ? 1 : 0.55);
          const c = (major ? white : grey).clone().lerp(grey, major ? 0.55 : 0).multiplyScalar(f);
          pos.push(x, floorY, z);
          col.push(c.r, c.g, c.b);
        }
      }
    };
    for (let i = -half; i <= half; i++) {
      const major = i % 5 === 0;
      seg(i, -half, i, half, major);
      seg(-half, i, half, i, major);
    }
    const gg = new THREE.BufferGeometry();
    gg.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    gg.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    const grid = new THREE.LineSegments(gg, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.15, depthWrite: false,
      blending: THREE.AdditiveBlending,
    }));
    grid.name = 'floor-grid';
    // vertex colours carry the radial falloff; the x5 material gain lifts the palette grey so that at
    // opacity .15 (additive on black) it reads as a faint etched plane rather than vanishing entirely
    grid.material.color = new THREE.Color(5, 5, 5);
    this.stage.add(grid);

    // registration cross under the tower axis
    const cr = 1.2;
    const crossG = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-cr, floorY, 0), new THREE.Vector3(cr, floorY, 0),
      new THREE.Vector3(0, floorY, -cr), new THREE.Vector3(0, floorY, cr),
    ]);
    this.stage.add(new THREE.LineSegments(crossG, new THREE.LineBasicMaterial({
      color: C.blue, transparent: true, opacity: 0.9,
    })));

    // footprint outline on the floor (projected envelope of the widest layer)
    const fw = bounds.maxW / 2 + 0.6;
    const fp = new THREE.BufferGeometry().setFromPoints([
      [-fw, -fw], [fw, -fw], [fw, fw], [-fw, fw], [-fw, -fw],
    ].map(([x, z]) => new THREE.Vector3(x, floorY + 0.001, z)));
    this.stage.add(new THREE.Line(fp, new THREE.LineDashedMaterial({
      color: C.white, transparent: true, opacity: 0.18, dashSize: 0.3, gapSize: 0.25,
    })).computeLineDistances());

    // depth ruler on the screen-right side of the tower (+x, -z), clear of glyph labels (left)
    const rx = bounds.maxW / 2 + 2.2, rz = -(bounds.maxW / 2 + 2.2);
    const top = bounds.max.y, bot = floorY;
    const rp = [rx, top, rz, rx, bot, rz];
    const n = L.order.length;
    const every = n > 40 ? 5 : 1;
    L.order.forEach((id, i) => {
      const y = L.get(id).y;
      const len = i % (every * 5) === 0 ? 0.7 : 0.35;
      rp.push(rx, y, rz, rx + len * 0.7071, y, rz - len * 0.7071);
      if (i % every === 0) {
        const s = textSprite(String(i).padStart(2, '0'), { color: CSS.dim, height: 0.8, align: 'left' });
        s.position.set(rx + 0.85, y, rz - 0.85);
        s.layers.set(LABEL_LAYER);
        this.stage.add(s);
        this._labels.push({ sprite: s, aspect: s.scale.x / s.scale.y, px: LABEL_PX, layer: null });
      }
    });
    const rg = new THREE.BufferGeometry();
    rg.setAttribute('position', new THREE.Float32BufferAttribute(rp, 3));
    this.stage.add(new THREE.LineSegments(rg, new THREE.LineBasicMaterial({
      color: C.white, transparent: true, opacity: 0.28,
    })));
    const cap = textSprite('DEPTH', { color: CSS.dim, height: 0.7, align: 'left', weight: 700 });
    cap.position.set(rx + 0.85, top + 0.9, rz - 0.85);
    cap.layers.set(LABEL_LAYER);
    this.stage.add(cap);
    this._labels.push({ sprite: cap, aspect: cap.scale.x / cap.scale.y, px: LABEL_PX - 1, layer: null });
  }

  // DOM: PiP frame, hover tag ----------------------------------------------------------------------

  _buildOverlays() {
    const host = this.canvas.parentElement ?? document.body;
    const pip = document.createElement('div');
    pip.id = 'pip';
    pip.innerHTML = `
      <span class="pip-c tl"></span><span class="pip-c tr"></span><span class="pip-c bl"></span><span class="pip-c br"></span>
      <div class="pip-head"><span class="pip-tag">FOCUS</span><span class="pip-id"></span></div>
      <div class="pip-foot"><span class="pip-kind"></span><span class="pip-meta"></span></div>`;
    host.appendChild(pip);
    this._pipEl = pip;

    const tip = document.createElement('div');
    tip.id = 'hover-tag';
    host.appendChild(tip);
    this._tipEl = tip;
    this._syncPipLabel();
  }

  _layoutPipFrame() {
    if (!this._pipEl) return;
    const h = this._h;
    const r = this._pip;
    Object.assign(this._pipEl.style, {   // the frame is fixed-positioned: add the canvas's own page offset
      left: `${this._rect.left + r.x}px`, top: `${this._rect.top + h - r.y - r.h}px`, width: `${r.w}px`, height: `${r.h}px`,
    });
  }

  _syncPipLabel() {
    if (!this._pipEl) return;
    const { layer, unit } = this.store.selection;
    const node = layer ? this.store.node(layer) : null;
    this._pipEl.classList.toggle('on', !!node && this.pipEnabled);
    if (!node) return;
    this._pipEl.querySelector('.pip-id').textContent = unit === null ? node.id : `${node.id} · u${unit}`;
    this._pipEl.querySelector('.pip-kind').textContent = node.kind.toUpperCase();
    const units = node.n_units ? `${node.n_units} units` : '';
    const params = node.params ? `${fmtCount(node.params)} params` : '';
    this._pipEl.querySelector('.pip-meta').textContent = [node.label, units, params].filter(Boolean).join('  ·  ');
    const b = this.layout?.get(layer);
    if (b) {
      this._pipTarget.set(b.x, b.y, b.z);
      this._pipHalf = Math.max(b.w * 0.78, b.h * 1.6, 2.2);
    }
  }

  // picking --------------------------------------------------------------------------------------

  _viewAt(clientX, clientY) {
    const x = clientX - this._rect.left, y = clientY - this._rect.top;
    const w = this._w, h = this._h;
    const p = this._pip;
    const inPip = this._pipActive() && x >= p.x && x <= p.x + p.w && (h - y) >= p.y && (h - y) <= p.y + p.h;
    if (inPip) {
      return { camera: this.pipCamera, pip: true,
        ndc: new THREE.Vector2(((x - p.x) / p.w) * 2 - 1, (((h - y) - p.y) / p.h) * 2 - 1) };
    }
    return { camera: this.camera, pip: false,
      ndc: new THREE.Vector2((x / w) * 2 - 1, -(y / h) * 2 + 1) };
  }

  _pick(clientX, clientY) {
    const v = this._viewAt(clientX, clientY);
    let targets = this._pickables;
    if (v.pip) targets = this.layers.get(this.store.selection.layer)?.pickables ?? [];
    if (!targets.length) return { hit: null, pip: v.pip };
    this.raycaster.setFromCamera(v.ndc, v.camera);
    const hits = this.raycaster.intersectObjects(targets, true);
    for (const h of hits) {
      let o = h.object;
      while (o && o.userData.layerId === undefined) o = o.parent;
      if (!o) continue;
      const id = o.userData.layerId;
      const entry = this.layers.get(id);
      const unit = entry?.unitAt ? entry.unitAt(h) ?? null : null;
      return { hit: { layer: id, unit }, pip: v.pip };
    }
    return { hit: null, pip: v.pip };
  }

  _onPointerDown(e) {
    this._pointer.down = { x: e.clientX, y: e.clientY, button: e.button };
  }

  _onPointerUp(e) {
    const d = this._pointer.down;
    this._pointer.down = null;
    if (!d || d.button !== 0 || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 5) return;
    const { hit, pip } = this._pick(e.clientX, e.clientY);
    if (hit) this.store.select(hit.layer, hit.unit);
    else if (!pip) this.store.select(null, null);
  }

  _onPointerMove(e) {
    Object.assign(this._pointer, { x: e.clientX, y: e.clientY, inside: true, dirty: true });
  }

  _updateHover() {
    if (!this._pointer.dirty) return;
    this._pointer.dirty = false;
    const hit = this._pointer.inside && !this._pointer.down ? this._pick(this._pointer.x, this._pointer.y).hit : null;
    const key = hit ? `${hit.layer}/${hit.unit}` : null;
    if (key !== this._hoverKey) {
      this._hoverKey = key;
      this.canvas.style.cursor = hit ? 'pointer' : '';
      for (const fn of this._hoverFns) fn(hit);
    }
    const tip = this._tipEl;
    if (hit) {
      if (key !== this._tipKey) {          // touch text / class only when the target changes
        this._tipKey = key;
        const node = this.store.node(hit.layer);
        tip.textContent = `${hit.layer}${hit.unit !== null ? ` · u${hit.unit}` : ''}  ${node ? node.kind : ''}`;
        tip.classList.add('on');
      }
      tip.style.transform = `translate(${this._pointer.x + 14}px, ${this._pointer.y + 12}px)`;   // compositor-only
    } else if (this._tipKey !== null) {
      this._tipKey = null;
      tip.classList.remove('on');
    }
  }

  // frame loop -----------------------------------------------------------------------------------

  _pipActive() {
    return this.pipEnabled && !!this.store.selection.layer && this.layers.has(this.store.selection.layer);
  }

  _loop(timestamp) {
    this.timer.update(timestamp);
    const dt = Math.min(this.timer.getDelta(), 0.1);
    const t = this.timer.getElapsed();

    if (this._tween) {
      const tw = this._tween;
      tw.t = Math.min(1, tw.t + dt / tw.duration);
      const k = easeInOut(tw.t);
      this.controls.target.lerpVectors(tw.fromTarget, tw.toTarget, k);
      this.camera.position.copy(this.controls.target).add(tw.offset);
      this.camera.zoom = THREE.MathUtils.lerp(tw.fromZoom, tw.toZoom, k);
      this.camera.updateProjectionMatrix();
      if (this._pointer.inside) this._pointer.dirty = true;
      if (tw.t >= 1) this._tween = null;
    }
    this.controls.update();
    this._updateHover();
    this._updateLabelScale();
    for (const fn of this._ticks) {
      try { fn(dt, t); } catch (err) { console.error('[neuralmap] tick', err); }
    }

    const r = this.renderer;
    r.setScissorTest(false);
    r.setViewport(0, 0, this._w, this._h);
    this.composer.render(dt);

    if (this._pipActive()) this._renderPip(t, dt);
  }

  _renderPip(t, dt) {
    const sel = this.store.selection.layer;
    // slow azimuthal drift, like a specimen on a turntable
    const az = Math.PI / 4 + t * 0.18;
    const el = 0.52;
    const cam = this.pipCamera;
    cam.position.set(Math.cos(az) * Math.cos(el), Math.sin(el), Math.sin(az) * Math.cos(el))
      .multiplyScalar(CAM_DIST).add(this._pipTarget);
    cam.lookAt(this._pipTarget);
    const p = this._pip;
    const a = p.w / Math.max(1, p.h);
    const v = this._pipHalf;
    cam.left = -v * a; cam.right = v * a; cam.top = v; cam.bottom = -v;
    cam.updateProjectionMatrix();

    // isolate the selected layer
    const hidden = this._hidden;
    hidden.length = 0;
    if (this.stage.visible) { this.stage.visible = false; hidden.push(this.stage); }
    if (this.fx.visible) { this.fx.visible = false; hidden.push(this.fx); }
    for (const [id, e] of this.layers) if (id !== sel && e.object.visible) { e.object.visible = false; hidden.push(e.object); }
    // the PiP frame already marks the selection: a bright yellow outline would bloom over the magnified
    // layer and tint the whole view olive, so the glyph draws a neutral outline for this pass
    const pipStyle = this.layers.get(sel)?.object.userData.pipStyle;
    pipStyle?.(true);

    const r = this.renderer;
    r.setViewport(p.x, p.y, p.w, p.h);
    r.setScissor(p.x, p.y, p.w, p.h);
    r.setScissorTest(true);
    this.pipComposer.render(dt);
    r.setScissorTest(false);
    r.setViewport(0, 0, this._w, this._h);
    pipStyle?.(false);

    for (let i = 0; i < hidden.length; i++) hidden[i].visible = true;
    hidden.length = 0;
  }

  /** Keep ruler labels a constant on-screen size (orthographic: world size = px * world-per-pixel). */
  _updateLabelScale() {
    if (!this._labels.length) return;
    const zoom = this.camera.zoom;
    if (zoom === this._lz && this._viewHalf === this._lv && this._h === this._lh && this._labelKey) return;
    this._lz = zoom; this._lv = this._viewHalf; this._lh = this._h; this._labelKey = 'ok';
    const worldPerPx = (2 * this._viewHalf) / (zoom * this._h);
    for (const l of this._labels) {
      const hgt = l.px * worldPerPx * (l.sprite.userData.capRatio ?? 1);   // l.px = cap height in CSS px
      l.sprite.scale.set(hgt * (l.sprite.userData.aspect ?? l.aspect), hgt, 1);
    }
  }
}

/** Dispose every geometry, material and texture under `root` (does not detach it). */
export function disposeTree(root) {
  root.traverse((o) => {
    o.geometry?.dispose?.();
    const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    for (const m of mats) {
      for (const v of Object.values(m)) if (v && v.isTexture) v.dispose();
      m.dispose?.();
    }
  });
}

export function fmtCount(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}
