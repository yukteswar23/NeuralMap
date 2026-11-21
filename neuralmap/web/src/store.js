// Single source of UI truth. Everything visual subscribes to its events:
//   'graph'  detail: graph
//   'frame'  detail: {frame, live}   ONE frame appended by addFrame() (live stream). Animations such as
//                                    signal-flow pulses should react to this event only, when detail.live.
//   'frames' detail: {added, total}  a bulk load / gap fill via setFrames(): no per-frame animation
//   'cursor' detail: {cursor, prev, frame, follow, source}  (pulse.js decides which moves animate)
//            source: 'user' (setCursor: scrub / replay play), 'live' (followed a new live frame),
//                    'bulk' (setFrames), 'replace' (the frame under the cursor was replaced),
//                    'follow' (setFollow jumped to the newest frame)
//   'follow' detail: {follow}        follow mode changed (space / LIVE / scrubbing off or onto the newest frame)
//   'select' detail: {layer, unit}
//   'select-neuron' detail: {id, layer, index}
//   'hover-cluster' detail: {cluster}
//   'roles'  detail: {roles, topk}
//
// Memory policy (documented caps; frames themselves are never dropped):
//   - scalars (act_mean, act_std, dead_frac, sat_frac, grad_norm, weight_norm, update_ratio), act_hist
//     (32 ints) and attn scalars (entropy/diag/prev/first per head) are kept for every frame;
//     identical hist_edges arrays are shared between consecutive frames.
//   - unit_act is stored as a Float32Array and kept for the newest UNIT_ACT_FRAMES frames.
//   - heavy payloads (feature_maps, attn.patterns: base64 thumbnails) are kept for the newest
//     FULL_PAYLOAD_FRAMES frames. Trimmed frames carry `trimmed: {payload, units}` flags.
//   Rough cost per frame and layer after trimming: ~0.4 KB, i.e. ~65 MB for 10k frames x 16 layers.

export const FULL_PAYLOAD_FRAMES = 200;
export const UNIT_ACT_FRAMES = 2000;

const val = (f, layer, key) => {
  const v = f.layers?.[layer]?.[key];
  return v === undefined ? null : v;
};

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
    this.neuronSelection = null;
    this.hoveredCluster = null;
    this._nodes = new Map();
    this._series = new Map();       // layer -> Map(key -> [{step, v}]): lazily created, kept parallel to
                                    // frames in place (append / overwrite / splice) so held views stay live
    this._trimPayload = 0;          // next frame index whose heavy payload may be trimmed
    this._trimUnits = 0;            // next frame index whose unit_act may be trimmed
    // Run-wide normalisers, updated at insert from every loaded frame (before any trimming).
    // Replay: everything is loaded first, so a frame always renders the same. Live: monotone growth.
    this.runStats = {
      unitMax: new Map(),       // layer -> max unit_act (per-unit mean |act|) over all loaded frames
      meanAbsMax: new Map(),    // layer -> max over frames of mean(unit_act)  (layer mean |act|)
      meanAbsMaxAll: 0,         // max of meanAbsMax over layers
      gradLogLo: Infinity,      // min / max log10 grad_norm over all layers and frames
      gradLogHi: -Infinity,
    };
  }

  _observe(f) {
    const R = this.runStats;
    for (const [id, st] of Object.entries(f.layers ?? {})) {
      if (!st) continue;
      const ua = st.unit_act;
      if (ua && ua.length) {
        let mx = R.unitMax.get(id) ?? 0, sum = 0, n = 0;
        for (let i = 0; i < ua.length; i++) {
          const v = ua[i];
          if (Number.isFinite(v)) { if (v > mx) mx = v; sum += v; n++; }
        }
        R.unitMax.set(id, mx);
        if (n) {
          const m = sum / n;
          if (m > (R.meanAbsMax.get(id) ?? 0)) R.meanAbsMax.set(id, m);
          if (m > R.meanAbsMaxAll) R.meanAbsMaxAll = m;
        }
      }
      const g = st.grad_norm;
      if (g > 0 && Number.isFinite(g)) {
        const lg = Math.log10(g);
        if (lg < R.gradLogLo) R.gradLogLo = lg;
        if (lg > R.gradLogHi) R.gradLogHi = lg;
      }
    }
  }

  _emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }

  setMeta(meta, live = this.live) {
    this.meta = meta ?? {};
    this.live = !!live;
    const was = this.follow;
    this.follow = this.live;
    if (this.follow !== was) this._emit('follow', { follow: this.follow });
  }

  setGraph(g) {
    this.graph = g;
    this._nodes = new Map((g?.nodes ?? []).map((n) => [n.id, n]));
    if (this.selection.layer && !this._nodes.has(this.selection.layer)) this.select(null, null);
    this._emit('graph', g);
  }

  node(id) { return this._nodes.get(id) ?? null; }

  // frames ---------------------------------------------------------------------------------------

  /** Append one (live) frame. Emits 'frame' {frame, live} and, when following, 'cursor'. */
  addFrame(f) {
    const r = this._insert(f);
    if (!r) return;
    this._trim();
    this._emit('frame', { frame: f, live: this.live });
    if (this.follow || this.cursor < 0) this._moveCursor(this.frames.length - 1, false, 'live');
    else if (r.index === this.cursor) this._moveCursor(this.cursor, true, 'replace');   // current frame replaced
  }

  /** Bulk load (initial frames, gap fills). Emits one 'frames' event and at most one 'cursor'. */
  setFrames(frames) {
    let added = 0;
    let touchedCursor = false;
    for (const f of frames ?? []) {
      const r = this._insert(f);
      if (!r) continue;
      added++;
      if (r.index === this.cursor) touchedCursor = true;
    }
    if (!added) return;
    this._trim();
    this._emit('frames', { added, total: this.frames.length });
    if (this.follow || this.cursor < 0) this._moveCursor(this.frames.length - 1, true, 'bulk');
    else if (touchedCursor) this._moveCursor(this.cursor, true, 'bulk');
  }

  /** Insert keeping step order. Returns {index, replaced} or null for invalid input. */
  _insert(f) {
    if (!f || typeof f.step !== 'number') return null;
    this._compact(f);
    this._observe(f);
    const fr = this.frames;
    const last = fr[fr.length - 1];
    if (!last || f.step > last.step) {
      fr.push(f);
      this._appendSeries(f);
      return { index: fr.length - 1, replaced: false };
    }
    let i = fr.length - 1;
    while (i >= 0 && fr[i].step > f.step) i--;
    if (i >= 0 && fr[i].step === f.step) {
      fr[i] = f;
      this._seriesAt(i, f, false);                 // update views in place (same array objects)
      return { index: i, replaced: true };
    }
    fr.splice(i + 1, 0, f);
    this._seriesAt(i + 1, f, true);
    if (this.cursor > i) this.cursor++;
    this._trimPayload = Math.min(this._trimPayload, i + 1);
    this._trimUnits = Math.min(this._trimUnits, i + 1);
    return { index: i + 1, replaced: false };
  }

  /** Normalise a frame for compact storage. */
  _compact(f) {
    const prev = this.frames[this.frames.length - 1];
    for (const [id, st] of Object.entries(f.layers ?? {})) {
      if (!st) continue;
      if (Array.isArray(st.unit_act)) st.unit_act = Float32Array.from(st.unit_act, (x) => (x == null ? NaN : x));
      const pe = prev?.layers?.[id]?.hist_edges;
      const e = st.hist_edges;
      if (pe && e && pe !== e && pe.length === e.length && e.every((x, k) => x === pe[k])) st.hist_edges = pe;
    }
  }

  _trim() {
    const n = this.frames.length;
    for (; this._trimPayload < n - FULL_PAYLOAD_FRAMES; this._trimPayload++) {
      const f = this.frames[this._trimPayload];
      for (const st of Object.values(f.layers ?? {})) {
        if (!st) continue;
        if (st.feature_maps) st.feature_maps = null;
        if (st.attn?.patterns) st.attn.patterns = null;
      }
      f.trimmed = { ...f.trimmed, payload: true };
      this._nullSeries(this._trimPayload, 'feature_maps');   // attn is trimmed in place (same object)
    }
    for (; this._trimUnits < n - UNIT_ACT_FRAMES; this._trimUnits++) {
      const f = this.frames[this._trimUnits];
      for (const st of Object.values(f.layers ?? {})) if (st) st.unit_act = null;
      f.trimmed = { ...f.trimmed, units: true };
      this._nullSeries(this._trimUnits, 'unit_act');
    }
  }

  _nullSeries(index, key) {
    for (const lm of this._series.values()) {
      const s = lm.get(key);
      if (s && s[index]) s[index].v = null;
    }
  }

  /** Keep every live history view parallel to `frames`: overwrite (replace) or splice (insert) one entry. */
  _seriesAt(index, f, insert) {
    for (const [layer, lm] of this._series) {
      for (const [key, s] of lm) {
        const e = { step: f.step, v: val(f, layer, key) };
        if (insert) s.splice(index, 0, e); else s[index] = e;
      }
    }
  }

  _appendSeries(f) {
    for (const [layer, lm] of this._series) {
      for (const [key, s] of lm) s.push({ step: f.step, v: val(f, layer, key) });
    }
  }

  setRoles({ roles, topk } = {}) {
    if (roles) this.roles = roles;
    if (topk) this.topk = topk;
    this._emit('roles', { roles: this.roles, topk: this.topk });
  }

  // cursor / selection -----------------------------------------------------------------------------

  /** Move the replay cursor. Landing on the newest frame of a live run re-enables follow. */
  setCursor(i) {
    if (!this.frames.length) return;
    const c = Math.max(0, Math.min(this.frames.length - 1, Math.round(i)));
    const was = this.follow;
    this.follow = this.live && c === this.frames.length - 1;
    this._moveCursor(c, true, 'user');
    if (this.follow !== was) this._emit('follow', { follow: this.follow });
  }

  setFollow(on) {
    const was = this.follow;
    this.follow = !!on;
    if (this.follow && this.frames.length) this._moveCursor(this.frames.length - 1, true, 'follow');
    if (this.follow !== was) this._emit('follow', { follow: this.follow });
  }

  _moveCursor(c, force = false, source = 'user') {
    if (c === this.cursor && !force) return;
    const prev = this.cursor;
    this.cursor = c;
    this._emit('cursor', { cursor: c, prev, frame: this.current(), follow: this.follow, source });
  }

  select(layer, unit = null) {
    const l = layer ?? null;
    const u = l === null ? null : (unit ?? null);
    if (l === this.selection.layer && u === this.selection.unit) return;
    this.selection = { layer: l, unit: u };
    const prevNeuron = this.neuronSelection;
    this.neuronSelection = l !== null && Number.isInteger(u) && u >= 0 ? `${l}:${u}` : null;
    this._emit('select', { ...this.selection });
    if (this.neuronSelection !== prevNeuron) this._emit('select-neuron', {
      id: this.neuronSelection, layer: l, index: this.neuronSelection ? u : null,
    });
  }

  /** Select a canonical `layer:index` neuron id; null clears the shared layer/neuron selection. */
  selectNeuron(id) {
    if (id === null || id === undefined) { this.select(null, null); return; }
    const m = /^(.*):(\d+)$/.exec(String(id));
    if (!m || !m[1]) return;
    this.select(m[1], Number(m[2]));
  }

  hoverCluster(id) {
    const cluster = Number.isInteger(id) && id >= 0 ? id : null;
    if (cluster === this.hoveredCluster) return;
    this.hoveredCluster = cluster;
    this._emit('hover-cluster', { cluster });
  }

  current() { return this.frames[this.cursor] ?? null; }

  // queries ----------------------------------------------------------------------------------------

  /**
   * [{step, v}] across all frames for LayerStats[key] (v null where missing). The returned array is a
   * stable, store-owned view that grows in place as frames arrive (O(1) amortised): treat it as read-only.
   */
  history(layerId, key) {
    let lm = this._series.get(layerId);
    if (!lm) { lm = new Map(); this._series.set(layerId, lm); }
    let s = lm.get(key);
    if (!s) {
      s = this.frames.map((f) => ({ step: f.step, v: val(f, layerId, key) }));
      lm.set(key, s);
    }
    return s;
  }

  /** [{step, v}] of one sampled unit's mean |act| over frames that still carry unit_act. */
  unitHistory(layerId, unitIndex) {
    const out = [];
    for (const f of this.frames) {
      const ua = f.layers?.[layerId]?.unit_act;
      if (ua && unitIndex < ua.length) out.push({ step: f.step, v: Number.isNaN(ua[unitIndex]) ? null : ua[unitIndex] });
    }
    return out;
  }

  /** Alerts from the last `window` frames up to `upto` (inclusive); default: everything up to the cursor. */
  alerts({ upto = this.cursor, window = Infinity } = {}) {
    const out = [];
    const lo = Math.max(0, upto - window + 1);
    for (let i = lo; i <= upto && i < this.frames.length; i++) {
      for (const a of this.frames[i].alerts ?? []) out.push(a);
    }
    return out;
  }
}
