// AtlasScene: the isometric instrument. Owns renderer, cameras, post-processing, picking and the
// picture-in-picture focus view. Layer visuals are supplied from outside via addLayerObject().

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { C, CSS, FONT } from './theme.js';

const ISO_DIR = new THREE.Vector3(1, 0.82, 1).normalize();
const CAM_DIST = 400;
const BLOOM = { strength: 0.9, radius: 0.4, threshold: 0.15 };
const PIP_FRACTION = 0.3;     // PiP width as a fraction of the viewport width
const PIP_ASPECT = 4 / 3;
const PIP_BG = C.bg;
const easeInOut = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

/** Crisp monospace text as a camera-facing sprite. height = world units of the cap height box. */
export function textSprite(text, { color = CSS.dim, height = 0.5, weight = 400, align = 'center' } = {}) {
  const px = 64;
  const font = `${weight} ${px}px ${FONT}`;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  ctx.font = font;
  const w = Math.ceil(ctx.measureText(text).width) + 16;
  canvas.width = w;
  canvas.height = px + 16;
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 8, canvas.height / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
  const s = new THREE.Sprite(mat);
  s.scale.set(height * (canvas.width / canvas.height), height, 1);
  s.center.set(align === 'left' ? 0 : align === 'right' ? 1 : 0.5, 0.5);
  s.renderOrder = 10;
  return s;
}

export class AtlasScene {
  constructor(canvas, store) {
    this.canvas = canvas;
    this.store = store;
    this.layout = null;
    this.layers = new Map();          // id -> {object, pickables, unitAt}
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
    this.composer = this._makeComposer(this.camera, null);
    this.pipComposer = this._makeComposer(this.pipCamera, PIP_BG);

    // DOM overlays -----------------------------------------------------------------------------
    this._buildOverlays();

    // events -----------------------------------------------------------------------------------
    this._onResize = () => this.resize();
    window.addEventListener('resize', this._onResize);
    canvas.addEventListener('pointerdown', (e) => this._onPointerDown(e));
    canvas.addEventListener('pointerup', (e) => this._onPointerUp(e));
    canvas.addEventListener('pointermove', (e) => this._onPointerMove(e));
    canvas.addEventListener('pointerleave', () => { this._pointer.inside = false; this._pointer.dirty = true; });
    canvas.addEventListener('dblclick', () => { if (this.store.selection.layer) this.focus(this.store.selection.layer); });
    store.addEventListener('select', () => this._syncPipLabel());

    this.raycaster = new THREE.Raycaster();
    this.timer = new THREE.Timer();
    this.resize();
    this._loop = this._loop.bind(this);
    this.renderer.setAnimationLoop(this._loop);
  }

  _makeComposer(camera, clearColor) {
    const composer = new EffectComposer(this.renderer);
    const pass = new RenderPass(this.scene, camera);
    if (clearColor !== null) { pass.clearColor = new THREE.Color(clearColor); pass.clearAlpha = 1; }
    composer.addPass(pass);
    const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), BLOOM.strength, BLOOM.radius, BLOOM.threshold);
    composer.addPass(bloom);
    composer.addPass(new OutputPass());
    composer.bloom = bloom;
    return composer;
  }

  // ---------------------------------------------------------------------------------------------
  // public API
  // ---------------------------------------------------------------------------------------------

  /** Install the tower layout: builds floor grid + depth ruler and frames the camera. */
  setLayout(layout) {
    this.layout = layout;
    this._buildStage();
    this.fit();
    this._syncPipLabel();
  }

  /** Register the visual for a layer. pickables are raycast; unitAt(hit) -> unit index | null. */
  addLayerObject(id, object3d, pickables = [], unitAt = null) {
    this.removeLayerObject(id);
    const box = this.layout?.get(id);
    if (box && object3d.position.lengthSq() === 0) object3d.position.set(box.x, box.y, box.z);
    object3d.userData.layerId = id;
    for (const p of pickables) p.userData.layerId = id;
    this.world.add(object3d);
    this.layers.set(id, { object: object3d, pickables, unitAt });
    this._rebuildPickables();
  }

  removeLayerObject(id) {
    const e = this.layers.get(id);
    if (!e) return;
    this.world.remove(e.object);
    this.layers.delete(id);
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
    const { ex, ey } = this._extents(this.camera, min, max, centre);
    const aspect = this._size().w / Math.max(1, this._size().h);
    this._viewHalf = Math.max(ey, ex / aspect) * 1.12;
    this.camera.zoom = 1;
    this._applyFrustum();
    this.controls.update();
  }

  resize() {
    const { w, h } = this._size();
    this.renderer.setSize(w, h, false);
    const pr = this.renderer.getPixelRatio();
    this.composer.setPixelRatio(pr);
    this.composer.setSize(w, h);
    const pip = this.pipRect();
    this.pipComposer.setPixelRatio(pr);
    this.pipComposer.setSize(pip.w, pip.h);
    this._applyFrustum();
    this._layoutPipFrame();
  }

  /** PiP viewport in CSS pixels, origin bottom-left (WebGL convention). */
  pipRect() {
    const { w, h } = this._size();
    const pw = Math.round(w * PIP_FRACTION);
    const ph = Math.round(Math.min(pw / PIP_ASPECT, h * 0.45));
    return { x: w - pw - this.pipInsets.right, y: this.pipInsets.bottom, w: pw, h: ph };
  }

  setPipInsets({ right = this.pipInsets.right, bottom = this.pipInsets.bottom } = {}) {
    this.pipInsets = { right, bottom };
    this.resize();
  }

  dispose() {
    this.renderer.setAnimationLoop(null);
    window.removeEventListener('resize', this._onResize);
    this.controls.dispose();
    this.composer.dispose?.();
    this.pipComposer.dispose?.();
    this.renderer.dispose();
  }

  // ---------------------------------------------------------------------------------------------
  // internals
  // ---------------------------------------------------------------------------------------------

  _size() {
    return { w: this.canvas.clientWidth || window.innerWidth, h: this.canvas.clientHeight || window.innerHeight };
  }

  _applyFrustum() {
    const { w, h } = this._size();
    const a = w / Math.max(1, h);
    const v = this._viewHalf;
    Object.assign(this.camera, { left: -v * a, right: v * a, top: v, bottom: -v });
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

  _disposeGroup(g) {
    g.traverse((o) => {
      o.geometry?.dispose?.();
      if (o.material) { o.material.map?.dispose?.(); o.material.dispose?.(); }
    });
    g.clear();
  }

  /** Floor grid with radial falloff, registration cross, and a depth ruler beside the tower. */
  _buildStage() {
    this._disposeGroup(this.stage);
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
        this.stage.add(s);
      }
    });
    const rg = new THREE.BufferGeometry();
    rg.setAttribute('position', new THREE.Float32BufferAttribute(rp, 3));
    this.stage.add(new THREE.LineSegments(rg, new THREE.LineBasicMaterial({
      color: C.white, transparent: true, opacity: 0.28,
    })));
    const cap = textSprite('DEPTH', { color: CSS.dim, height: 0.7, align: 'left', weight: 700 });
    cap.position.set(rx + 0.85, top + 0.9, rz - 0.85);
    this.stage.add(cap);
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
    const { h } = this._size();
    const r = this.pipRect();
    Object.assign(this._pipEl.style, {
      left: `${r.x}px`, top: `${h - r.y - r.h}px`, width: `${r.w}px`, height: `${r.h}px`,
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
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left, y = clientY - rect.top;
    const { h } = this._size();
    const p = this.pipRect();
    const inPip = this._pipActive() && x >= p.x && x <= p.x + p.w && (h - y) >= p.y && (h - y) <= p.y + p.h;
    if (inPip) {
      return { camera: this.pipCamera, pip: true,
        ndc: new THREE.Vector2(((x - p.x) / p.w) * 2 - 1, (((h - y) - p.y) / p.h) * 2 - 1) };
    }
    return { camera: this.camera, pip: false,
      ndc: new THREE.Vector2((x / rect.width) * 2 - 1, -(y / rect.height) * 2 + 1) };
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
    this.canvas.style.cursor = hit ? 'pointer' : '';
    const key = hit ? `${hit.layer}/${hit.unit}` : null;
    if (key !== this._hoverKey) {
      this._hoverKey = key;
      for (const fn of this._hoverFns) fn(hit);
    }
    const tip = this._tipEl;
    if (hit) {
      const node = this.store.node(hit.layer);
      tip.textContent = `${hit.layer}${hit.unit !== null ? ` · u${hit.unit}` : ''}  ${node ? node.kind : ''}`;
      tip.style.transform = `translate(${this._pointer.x + 14}px, ${this._pointer.y + 12}px)`;
      tip.classList.add('on');
    } else {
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
      if (tw.t >= 1) this._tween = null;
    }
    this.controls.update();
    this._updateHover();
    for (const fn of this._ticks) {
      try { fn(dt, t); } catch (err) { console.error('[neuralmap] tick', err); }
    }

    const r = this.renderer;
    const { w, h } = this._size();
    r.setScissorTest(false);
    r.setViewport(0, 0, w, h);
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
    const p = this.pipRect();
    const a = p.w / Math.max(1, p.h);
    const v = this._pipHalf;
    Object.assign(cam, { left: -v * a, right: v * a, top: v, bottom: -v });
    cam.updateProjectionMatrix();

    // isolate the selected layer
    const hidden = [];
    for (const o of [this.stage, this.fx]) if (o.visible) { o.visible = false; hidden.push(o); }
    for (const [id, e] of this.layers) if (id !== sel && e.object.visible) { e.object.visible = false; hidden.push(e.object); }

    const r = this.renderer;
    r.setViewport(p.x, p.y, p.w, p.h);
    r.setScissor(p.x, p.y, p.w, p.h);
    r.setScissorTest(true);
    this.pipComposer.render(dt);
    r.setScissorTest(false);
    r.setViewport(0, 0, this._size().w, this._size().h);

    for (const o of hidden) o.visible = true;
  }
}

export function fmtCount(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}
