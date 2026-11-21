// Census client (spec §4, §6): fetch + decode the binary census arrays, interpolate positions between
// censuses, and the pure helpers the atlas renderer uses (metric colours, semantic-zoom levels, picking
// id codec). Node-safe: nothing here touches the DOM or three.js.
//
// One small fetch abstraction, censusSource(), serves both transports:
//   API mode    GET /api/census                -> census/index.json  ({format, provenance, censuses: [...]})
//               GET /api/census/<k>/meta       -> census/<k>/meta.json
//               GET /api/census/<k>/<array>    -> census/<k>/<array>.bin  (raw little-endian bytes)
//               (token appended as ?token=; a 404 on /api/census means "this run has no census")
//   static mode <run>/census/index.json, <run>/census/<k>/meta.json, <run>/census/<k>/<array>.bin
//
// Values shown to people (tooltips, colours, exports) always come from a measured census (`frame` in
// frameAt's result); only positions are eased between censuses, and the result says so (`interpolated`).

import { viridis } from './theme.js';

/** name -> [dtype, columns]; mirrors neuralmap/census/schema.py ARRAYS (all little-endian). */
export const ARRAYS = {
  pos: ['f16', 3], pos_raw: ['f16', 3], metrics: ['f16', 4], flags: ['u8', 1], layer: ['u16', 1],
  cluster: ['u16', 1], index: ['u32', 1], top: ['u16', 3], topv: ['f16', 3], box: ['u16', 12],
  in_id: ['u32', 3], in_s: ['f16', 3], out_id: ['u32', 3], out_s: ['f16', 3], e8: ['f16', 8],
};
/** Arrays the atlas needs to draw a census; the rest are fetched on demand (CensusStore.extra). */
export const CORE = ['pos', 'pos_raw', 'metrics', 'flags', 'layer', 'cluster', 'index'];
export const FLAG = { SILENT: 1, CONSTANT: 2, GRAD_STALE: 4, NO_SUPPORT: 8 };
export const METRIC_COLS = { mean_abs: 0, grad: 1, sat: 2, residual: 3 };

// ------------------------------------------------------------------------------------------------
// binary decoding
// ------------------------------------------------------------------------------------------------

let F16 = null;     // 65536-entry lookup table, built on first use (exact: every half is a float32)

function f16Table() {
  if (F16) return F16;
  F16 = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    F16[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return F16;
}

/** IEEE half (little-endian) -> Float32Array. Accepts an ArrayBuffer or a Uint16Array view. */
export function decodeF16(buf) {
  const src = buf instanceof Uint16Array ? buf : new Uint16Array(buf);
  const T = f16Table(), out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = T[src[i]];
  return out;
}

/** Raw bytes of census array `name` -> typed array (f16 decoded to Float32Array). */
export function decodeArray(name, buffer) {
  const spec = ARRAYS[name];
  if (!spec) throw new Error(`unknown census array: ${name}`);
  switch (spec[0]) {
    case 'f16': return decodeF16(buffer);
    case 'u8': return new Uint8Array(buffer);
    case 'u16': return new Uint16Array(buffer);
    default: return new Uint32Array(buffer);
  }
}

// ------------------------------------------------------------------------------------------------
// time
// ------------------------------------------------------------------------------------------------

/** out[i] = a[i] + (b[i] - a[i]) * t. Returns out. */
export function interpolate(a, b, t, out) {
  if (t <= 0) { out.set(a); return out; }
  if (t >= 1) { out.set(b); return out; }
  for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * t;
  return out;
}

/**
 * Census indices around `step` in sorted `steps`: {from, to, t, measured}. measured = the census index
 * when `step` is exactly a census step, else null (between censuses, or held before the first / after
 * the last). null when there are no censuses.
 */
export function bracket(steps, step) {
  const n = steps.length;
  if (!n) return null;
  if (step <= steps[0]) return { from: 0, to: 0, t: 0, measured: step === steps[0] ? 0 : null };
  if (step >= steps[n - 1]) return { from: n - 1, to: n - 1, t: 0, measured: step === steps[n - 1] ? n - 1 : null };
  let lo = 0, hi = n - 1;                       // steps[lo] <= step < steps[hi]
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (steps[mid] <= step) lo = mid; else hi = mid; }
  if (steps[lo] === step) return { from: lo, to: lo, t: 0, measured: lo };
  return { from: lo, to: hi, t: (step - steps[lo]) / (steps[hi] - steps[lo]), measured: null };
}

// ------------------------------------------------------------------------------------------------
// transport
// ------------------------------------------------------------------------------------------------

/**
 * The census fetch abstraction: {index(), meta(k), array(k, name)}. index() resolves to null when the
 * run has no census (404); other HTTP failures throw.
 */
export function censusSource({ base = '', token = null, runPath = null, fetchFn = (...a) => globalThis.fetch(...a) } = {}) {
  const run = runPath ? runPath.replace(/\/$/, '') : null;
  const root = base.replace(/\/$/, '');
  const url = (apiPath, staticPath) => {
    if (run !== null) return `${run}/census/${staticPath}`;
    const u = `${root}/api/census${apiPath}`;
    return token ? `${u}?token=${encodeURIComponent(token)}` : u;
  };
  const get = async (u, kind, optional = false) => {
    const res = await fetchFn(u, { cache: 'no-store' });
    if (!res.ok) {
      if (optional && res.status === 404) return null;
      throw new Error(`HTTP ${res.status} ${u}`);
    }
    return kind === 'json' ? res.json() : res.arrayBuffer();
  };
  return {
    isStatic: run !== null,
    index: () => get(url('', 'index.json'), 'json', true),
    meta: (k) => get(url(`/${k}/meta`, `${k}/meta.json`), 'json'),
    array: (k, name) => get(url(`/${k}/${name}`, `${k}/${name}.bin`), 'bin'),
  };
}

// ------------------------------------------------------------------------------------------------
// store
// ------------------------------------------------------------------------------------------------

/**
 * Census index + decoded frames. Events: 'index' (entries changed), 'load' ({k, frame}).
 * A CensusFrame is {k, step, n, meta, pos, pos_raw, metrics, flags, layer, cluster, index} (typed arrays).
 */
export class CensusStore extends EventTarget {
  constructor(source) {
    super();
    this.source = source;
    this.entries = [];           // index entries sorted by step
    this.steps = [];
    this.provenance = {};
    this.frames = new Map();     // k -> CensusFrame
    this._loading = new Map();   // k -> Promise<CensusFrame>
    this._out = null;            // reused interpolation buffer
  }

  /** Fetch census/index.json. Returns the sorted entries ([] when the run has no census). */
  async loadIndex() {
    const idx = await this.source.index();
    this.entries = [...(idx?.censuses ?? [])].sort((a, b) => a.step - b.step);
    this.steps = this.entries.map((e) => e.step);
    this.provenance = idx?.provenance ?? {};
    const keep = new Set(this.entries.map((e) => e.k));
    for (const k of [...this.frames.keys()]) if (!keep.has(k)) this.frames.delete(k);   // thinned away
    this.dispatchEvent(new CustomEvent('index', { detail: this.entries }));
    return this.entries;
  }

  get latest() { return this.entries.at(-1) ?? null; }

  /** Load (once) census k's meta and core arrays. */
  load(k) {
    if (this.frames.has(k)) return Promise.resolve(this.frames.get(k));
    if (this._loading.has(k)) return this._loading.get(k);
    const p = (async () => {
      const [meta, ...bufs] = await Promise.all([this.source.meta(k), ...CORE.map((name) => this.source.array(k, name))]);
      const frame = { k, step: meta.step, n: meta.n, meta };
      CORE.forEach((name, i) => { frame[name] = decodeArray(name, bufs[i]); });
      if (frame.pos.length !== 3 * frame.n) throw new Error(`census ${k}: pos has ${frame.pos.length / 3} rows, n=${frame.n}`);
      this.frames.set(k, frame);
      this.dispatchEvent(new CustomEvent('load', { detail: { k, frame } }));
      return frame;
    })();
    this._loading.set(k, p);
    p.catch(() => {}).finally(() => this._loading.delete(k));
    return p;
  }

  /** A non-core array of census k (edges, e8, top, box), decoded; cached on the frame. */
  async extra(k, name) {
    const frame = await this.load(k);
    if (!(name in frame)) frame[name] = decodeArray(name, await this.source.array(k, name));
    return frame[name];
  }

  /**
   * Positions at a (fractional) training step. mode 'aligned' eases between the two censuses around the
   * step; 'raw' never interpolates (each census has its own frame) and shows the nearest one.
   * Returns {pos, frame, measured, nearest, from, to, t, interpolated, pending} with census *k* values,
   * or null when nothing is loaded yet. `frame` is the nearest measured census (values for tooltips and
   * colours). Missing neighbours are requested; until they arrive the nearest loaded census is shown and
   * `pending` is true. `pos` is a reused buffer when interpolated: copy it to keep it.
   */
  frameAt(step, mode = 'aligned') {
    const b = bracket(this.steps, step);
    if (!b) return null;
    const E = this.entries;
    let { from, to, t } = b;
    if (mode === 'raw' && from !== to) { from = to = t < 0.5 ? from : to; t = 0; }
    const near = t < 0.5 ? from : to;
    let pending = false;
    for (const i of new Set([from, to])) if (!this.frames.has(E[i].k)) { pending = true; this.load(E[i].k).catch((err) => console.error('[neuralmap] census load', err)); }
    if (pending) {
      // nearest loaded census by step distance
      let best = -1;
      for (let i = 0; i < E.length; i++) {
        if (this.frames.has(E[i].k) && (best < 0 || Math.abs(E[i].step - step) < Math.abs(E[best].step - step))) best = i;
      }
      if (best < 0) return null;
      from = to = best; t = 0;
    }
    let fa = this.frames.get(E[from].k), fb = this.frames.get(E[to].k);
    const key = mode === 'raw' ? 'pos_raw' : 'pos';
    let pos = fa[key];
    const interpolated = from !== to && t > 0 && fa.n === fb.n;
    if (interpolated) {
      if (!this._out || this._out.length !== fa.pos.length) this._out = new Float32Array(fa.pos.length);
      pos = interpolate(fa.pos, fb.pos, t, this._out);
    } else if (from !== to) {
      // A model can change shape between censuses. Positions cannot be interpolated when neuron
      // counts differ, so keep positions and all measured values on the same nearest census.
      from = to = near;
      t = 0;
      fa = fb = this.frames.get(E[near].k);
      pos = fa[key];
    }
    const nearestIdx = pending ? from : near;
    const measured = !pending && b.measured !== null ? E[b.measured].k : null;
    return {
      pos, frame: this.frames.get(E[nearestIdx].k), measured, nearest: E[nearestIdx].k,
      from: E[from].k, to: E[to].k, t: interpolated ? t : 0, interpolated, pending,
    };
  }
}

// ------------------------------------------------------------------------------------------------
// semantic zoom
// ------------------------------------------------------------------------------------------------

/** ratio = camera distance / distance that fits the whole cloud. band = hysteresis fraction. */
export const ZOOM = { far: 1.7, near: 0.42, band: 0.08 };

/** 'far' (density + cluster labels) | 'mid' (points) | 'near' (points + index labels). */
export function zoomLevel(ratio, prev = null) {
  const { far, near, band } = ZOOM;
  if (prev === 'far' && ratio > far * (1 - band)) return 'far';
  if (prev === 'near' && ratio < near * (1 + band)) return 'near';
  if (ratio > far) return 'far';
  if (ratio < near) return 'near';
  return 'mid';
}

// ------------------------------------------------------------------------------------------------
// metric colours
// ------------------------------------------------------------------------------------------------

export const METRICS = ['layer', 'cluster', 'mean_abs', 'grad', 'status'];
export const METRIC_LABEL = {
  layer: 'Layer', cluster: 'Cluster', mean_abs: 'Mean $|a|$ (probe)', grad: '$\\|\\nabla w\\|_2$', status: 'Status',
};
export const STATUS = { ACTIVE: 0, SILENT: 1, SATURATED: 2, CONSTANT: 3 };
const STATUS_LABEL = ['active', 'silent on probe', 'saturated', 'constant on probe'];
const STATUS_COLOR = [0, 6, 1, 3];            // categorical palette slots
export const SAT_THRESHOLD = 0.5;             // rail fraction at or above which a neuron counts as saturated

/** Probe-conditioned status of one neuron (STATUS.*). */
export function statusOf(flags, sat) {
  if (flags & FLAG.SILENT) return STATUS.SILENT;
  if (sat >= SAT_THRESHOLD) return STATUS.SATURATED;
  if (flags & FLAG.CONSTANT) return STATUS.CONSTANT;
  return STATUS.ACTIVE;
}

const hexRGB = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

/** Nearest-rank quantiles of the finite values picked by `get(i)` (strided sample of <= 20 000). */
function quantiles(n, get, qs, keep = Number.isFinite) {
  const stride = Math.max(1, Math.floor(n / 20000));
  const s = [];
  for (let i = 0; i < n; i += stride) { const v = get(i); if (keep(v)) s.push(v); }
  if (!s.length) return null;
  s.sort((a, b) => a - b);
  return qs.map((q) => s[Math.round(q * (s.length - 1))]);
}

/**
 * Colour every neuron of a census frame by `metric` under theme tokens `theme`.
 * Returns {rgb: Uint8Array(3n), shape: Uint8Array(n), legend}. Categorical metrics (layer, cluster,
 * status) use the theme palette and add a marker shape once colours repeat; continuous metrics use
 * viridis (mean |a| linear from 0, gradient on log10), with zero / null values in the neutral colour.
 * legend: {kind: 'categorical', items: [{label, color, shape}]} | {kind: 'continuous', lo, hi, log, label}.
 */
export function metricColors(frame, metric, theme, out = null) {
  const n = frame.n;
  const rgb = out?.rgb?.length === 3 * n ? out.rgb : new Uint8Array(3 * n);
  const shape = out?.shape?.length === n ? out.shape : new Uint8Array(n);
  const pal = theme.categorical.map(hexRGB), P = pal.length;
  const dead = hexRGB(theme.dead);
  const put = (i, c) => { rgb[3 * i] = c[0]; rgb[3 * i + 1] = c[1]; rgb[3 * i + 2] = c[2]; };
  const M = frame.metrics;
  let legend;

  if (metric === 'layer' || metric === 'cluster') {
    const ids = metric === 'layer' ? frame.layer : frame.cluster;
    for (let i = 0; i < n; i++) { const c = ids[i]; put(i, pal[c % P]); shape[i] = Math.floor(c / P) % 4; }
    const names = metric === 'layer'
      ? (frame.meta?.layers ?? []).map((l) => l.id)
      : (frame.meta?.clusters ?? []).map((c) => `cluster ${c.id}`);
    if (metric === 'cluster' && !names.length) { let mx = -1; for (let i = 0; i < n; i++) if (ids[i] > mx) mx = ids[i]; for (let c = 0; c <= mx; c++) names.push(`cluster ${c}`); }
    legend = { kind: 'categorical', items: names.map((label, c) => ({ label, color: theme.categorical[c % P], shape: Math.floor(c / P) % 4 })) };
  } else if (metric === 'status') {
    const counts = [0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const s = statusOf(frame.flags[i], M[4 * i + 2]);
      put(i, pal[STATUS_COLOR[s]]); shape[i] = s; counts[s]++;
    }
    legend = { kind: 'categorical', items: STATUS_LABEL.map((label, s) => ({ label, color: theme.categorical[STATUS_COLOR[s]], shape: s, count: counts[s] })) };
  } else if (metric === 'mean_abs' || metric === 'grad') {
    const col = METRIC_COLS[metric], log = metric === 'grad';
    const get = (i) => M[4 * i + col];
    let lo, hi;
    if (log) {
      const q = quantiles(n, (i) => Math.log10(get(i)), [0.005, 0.995], (v) => Number.isFinite(v));
      [lo, hi] = q ?? [0, 1];
    } else {
      lo = 0;
      hi = quantiles(n, get, [0.995])?.[0] ?? 1;
    }
    const span = hi > lo ? hi - lo : 1;
    for (let i = 0; i < n; i++) {
      const v = get(i);
      shape[i] = 0;
      if (!Number.isFinite(v) || (log && !(v > 0))) { put(i, dead); continue; }
      put(i, viridis(((log ? Math.log10(v) : v) - lo) / span));
    }
    legend = { kind: 'continuous', lo: log ? 10 ** lo : lo, hi: log ? 10 ** hi : hi, log, label: METRIC_LABEL[metric], none: theme.dead };
  } else {
    throw new Error(`unknown metric: ${metric}`);
  }
  return { rgb, shape, legend };
}

// ------------------------------------------------------------------------------------------------
// GPU picking id codec (RGBA8; 0 = background)
// ------------------------------------------------------------------------------------------------

/** neuron index -> [r, g, b, a] bytes; stores index + 1 in 24 bits, alpha 255. */
export function encodeId(i) {
  const v = i + 1;
  return [v & 255, (v >> 8) & 255, (v >> 16) & 255, 255];
}

/** [r, g, b, a] bytes -> neuron index, or -1 for background / no hit. */
export function decodeId(r, g, b, a) {
  if (!a) return -1;
  const v = r | (g << 8) | (b << 16);
  return v ? v - 1 : -1;
}
