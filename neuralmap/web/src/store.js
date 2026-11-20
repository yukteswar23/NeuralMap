// Single source of UI truth. Everything visual subscribes to its events:
//   'graph'  detail: graph        'frame'  detail: frame (appended)
//   'cursor' detail: {cursor, frame, follow}
//   'select' detail: {layer, unit}            'roles' detail: {roles, topk}

export class Store extends EventTarget {
  constructor() {
    super();
    this.meta = {};
    this.graph = null;
    this.frames = [];
    this.topk = {};
    this.roles = {};
    this.live = false;
    this.cursor = -1;
    this.follow = false;
    this.selection = { layer: null, unit: null };
    this._nodes = new Map();
  }

  _emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }

  setMeta(meta, live = this.live) {
    this.meta = meta ?? {};
    this.live = !!live;
    this.follow = this.live;
  }

  setGraph(g) {
    this.graph = g;
    this._nodes = new Map((g?.nodes ?? []).map((n) => [n.id, n]));
    if (this.selection.layer && !this._nodes.has(this.selection.layer)) this.select(null, null);
    this._emit('graph', g);
  }

  node(id) { return this._nodes.get(id) ?? null; }

  /** Append a frame (kept in step order; duplicate steps replace the old frame). */
  addFrame(f) {
    if (!f || typeof f.step !== 'number') return;
    const last = this.frames[this.frames.length - 1];
    if (!last || f.step > last.step) {
      this.frames.push(f);
    } else {
      let i = this.frames.length - 1;
      while (i >= 0 && this.frames[i].step > f.step) i--;
      if (i >= 0 && this.frames[i].step === f.step) this.frames[i] = f;
      else { this.frames.splice(i + 1, 0, f); if (this.cursor > i) this.cursor++; }
    }
    this._emit('frame', f);
    if (this.follow || this.cursor < 0) this._moveCursor(this.frames.length - 1);
  }

  setFrames(frames) {
    for (const f of frames ?? []) this.addFrame(f);
  }

  setRoles({ roles, topk } = {}) {
    if (roles) this.roles = roles;
    if (topk) this.topk = topk;
    this._emit('roles', { roles: this.roles, topk: this.topk });
  }

  /** Move the replay cursor. Landing on the newest frame of a live run re-enables follow. */
  setCursor(i) {
    if (!this.frames.length) return;
    const c = Math.max(0, Math.min(this.frames.length - 1, Math.round(i)));
    this.follow = this.live && c === this.frames.length - 1;
    this._moveCursor(c, true);
  }

  setFollow(on) {
    this.follow = !!on;
    if (this.follow && this.frames.length) this._moveCursor(this.frames.length - 1, true);
  }

  _moveCursor(c, force = false) {
    if (c === this.cursor && !force) return;
    this.cursor = c;
    this._emit('cursor', { cursor: c, frame: this.current(), follow: this.follow });
  }

  select(layer, unit = null) {
    const l = layer ?? null;
    const u = l === null ? null : (unit ?? null);
    if (l === this.selection.layer && u === this.selection.unit) return;
    this.selection = { layer: l, unit: u };
    this._emit('select', { ...this.selection });
  }

  current() { return this.frames[this.cursor] ?? null; }

  /** [{step, v}] across all frames for LayerStats[key] (v is null where missing). */
  history(layerId, key) {
    return this.frames.map((f) => {
      const v = f.layers?.[layerId]?.[key];
      return { step: f.step, v: v === undefined ? null : v };
    });
  }

  /** Alerts from frames[from..upto] (inclusive), default: everything up to the cursor. */
  alerts({ upto = this.cursor, window = Infinity } = {}) {
    const out = [];
    const lo = Math.max(0, upto - window + 1);
    for (let i = lo; i <= upto && i < this.frames.length; i++) {
      for (const a of this.frames[i].alerts ?? []) out.push(a);
    }
    return out;
  }
}
