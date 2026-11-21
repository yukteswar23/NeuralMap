// Pure data shaping for the HUD / timeline / inspector: series extraction from store history views,
// the activation-histogram-over-time matrix, role badges, top-k sample classification. No DOM.

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

/** Store history [{step, v}] -> chart points [{x, y}]; y is null where missing / non-finite (or <= 0 when
 *  `positive`, for log axes), so the line breaks there instead of drawing garbage. `pick` maps v -> number. */
export function toPoints(hist, { positive = false, pick = null } = {}) {
  const out = new Array(hist?.length ?? 0);
  for (let i = 0; i < out.length; i++) {
    const e = hist[i];
    let v = e?.v;
    if (pick) v = v == null ? null : pick(v);
    out[i] = { x: e?.step, y: isNum(v) && (!positive || v > 0) ? v : null };
  }
  return out;
}

/** Value of `hist` at `step` (exact match) or null. Binary search: history views are in step order. */
export function valueAt(points, step) {
  let lo = 0, hi = (points?.length ?? 0) - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const s = points[mid].x;
    if (s === step) return points[mid].y;
    if (s < step) lo = mid + 1; else hi = mid - 1;
  }
  return null;
}

/** Bin edges for columns centred on each step (half-gap to the neighbours). */
export function stepEdges(steps) {
  const n = steps.length;
  if (!n) return [];
  if (n === 1) return [steps[0] - 0.5, steps[0] + 0.5];
  const e = new Array(n + 1);
  for (let i = 1; i < n; i++) e[i] = (steps[i - 1] + steps[i]) / 2;
  e[0] = steps[0] - (steps[1] - steps[0]) / 2;
  e[n] = steps[n - 1] + (steps[n - 1] - steps[n - 2]) / 2;
  return e;
}

const sameEdges = (a, b) => a === b || (a.length === b.length && a.every((x, k) => x === b[k]));

/**
 * Redistribute counts on edges `src` onto `dst` bins by overlap fraction (mass preserving). Both edge
 * arrays must be ascending; one merged sweep over them makes this O(src + dst) instead of O(src x dst)
 * (non-uniform edges are the norm once the recorder re-ranges a layer's histogram).
 */
export function rebin(counts, src, dst) {
  const nd = dst.length - 1;
  const out = new Array(Math.max(0, nd)).fill(0);
  let j = 0;
  for (let i = 0; i < counts.length; i++) {
    const c = counts[i];
    if (!isNum(c) || c === 0) continue;
    const a = src[i], b = src[i + 1];
    const wdt = b - a;
    if (!(wdt > 0)) continue;
    while (j > 0 && dst[j] > a) j--;                  // tolerate a non-monotone src (stay correct)
    while (j < nd && dst[j + 1] <= a) j++;            // first dst bin that ends after a
    for (let k = j; k < nd && dst[k] < b; k++) {
      const lo = Math.max(a, dst[k]), hi = Math.min(b, dst[k + 1]);
      if (hi > lo) out[k] += (c * (hi - lo)) / wdt;
    }
  }
  return out;
}

/**
 * Activation histogram over time.
 * countsHist / edgesHist: store history views of act_hist / hist_edges ([{step, v}], parallel).
 * Returns {matrix (rows x cols, row 0 = lowest bin, value log10(1 + count), null where no data),
 *          xEdges (cols+1 steps), yEdges (rows+1 activation values), vmax, cols} or null if empty.
 * Columns are merged (mean count) when there are more frames than `maxCols`. Frames with differing
 * bin edges are re-binned onto a common grid spanning all of them.
 */
export function histMatrix(countsHist, edgesHist, { maxCols = 400, rows = 32 } = {}) {
  const n = countsHist?.length ?? 0;
  if (!n) return null;
  let ref = null, uniform = true, lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const c = countsHist[i]?.v, e = edgesHist?.[i]?.v;
    if (!Array.isArray(c) || !Array.isArray(e) || e.length !== c.length + 1 || !e.every(isNum)) continue;
    if (!ref) ref = e; else if (!sameEdges(ref, e)) uniform = false;
    if (e[0] < lo) lo = e[0];
    if (e[e.length - 1] > hi) hi = e[e.length - 1];
  }
  if (!ref || !(hi > lo)) return null;
  const yEdges = uniform ? ref.slice() : Array.from({ length: rows + 1 }, (_, k) => lo + ((hi - lo) * k) / rows);
  const R = yEdges.length - 1;
  const steps = countsHist.map((e) => e.step);
  const fe = stepEdges(steps);
  const g = Math.max(1, Math.ceil(n / maxCols));
  const cols = Math.ceil(n / g);
  const matrix = Array.from({ length: R }, () => new Array(cols).fill(null));
  const xEdges = new Array(cols + 1);
  let vmax = 0;
  const acc = new Float64Array(R);
  for (let c = 0; c < cols; c++) {
    const i0 = c * g, i1 = Math.min(n, i0 + g);
    xEdges[c] = fe[i0];
    xEdges[c + 1] = fe[i1];
    acc.fill(0);
    let m = 0;
    for (let i = i0; i < i1; i++) {
      const cnt = countsHist[i]?.v, e = edgesHist?.[i]?.v;
      if (!Array.isArray(cnt) || !Array.isArray(e) || e.length !== cnt.length + 1) continue;
      const b = uniform ? cnt : rebin(cnt, e, yEdges);
      for (let r = 0; r < R; r++) acc[r] += isNum(b[r]) ? b[r] : 0;
      m++;
    }
    if (!m) continue;
    for (let r = 0; r < R; r++) {
      const v = Math.log10(1 + acc[r] / m);
      matrix[r][c] = v;
      if (v > vmax) vmax = v;
    }
  }
  return { matrix, xEdges, yEdges, vmax, cols };
}

/** Index of unit id `unit` in the layer's unit_act vector (sampled_units order), or -1. */
export function unitIndex(node, unit) {
  if (unit === null || unit === undefined || !node) return -1;
  const s = node.sampled_units;
  if (Array.isArray(s) && s.length) return s.indexOf(unit);
  return Number.isInteger(unit) && unit >= 0 ? unit : -1;
}

/**
 * Role badge. analysis.py marks heuristic interpretations with hypothesis=true and measured facts with
 * hypothesis=false. Hand-written roles (synth) may carry the hypothesis as a string next to measured
 * evidence. A role without a hypothesis field makes no claim and gets no badge.
 * -> {badge: 'MEASURED'|'HYPOTHESIS'|null, note: string|null}
 */
export function roleBadge(role) {
  if (!role) return null;
  const h = role.hypothesis;
  if (h === true) return { badge: 'HYPOTHESIS', note: null };
  if (h === false) return { badge: 'MEASURED', note: null };
  if (typeof h === 'string' && h.trim()) return { badge: 'MEASURED', note: h };
  return { badge: null, note: null };                 // no claim either way: no badge
}

/** Classify a top-k sample: 'text' (decoded string), 'tokens' (int ids), 'image' ({image: b64}) or 'unknown'. */
export function sampleKind(sample) {
  if (typeof sample === 'string') return 'text';
  if (Array.isArray(sample) && sample.every((v) => Number.isInteger(v))) return 'tokens';
  if (sample && typeof sample === 'object' && typeof sample.image === 'string') return 'image';
  return 'unknown';
}

/** Up to `n` alerts newest-first from frames[0..upto], optionally only for `layer`. Walks backwards. */
export function recentAlerts(frames, upto, n = 6, layer = undefined) {
  const out = [];
  for (let i = Math.min(upto, (frames?.length ?? 0) - 1); i >= 0 && out.length < n; i--) {
    const al = frames[i].alerts;
    if (!al?.length) continue;
    for (let k = al.length - 1; k >= 0 && out.length < n; k--) {
      if (layer === undefined || al[k].layer === layer) out.push(al[k]);
    }
  }
  return out;
}

/** True when the layer has no recorded statistics in any frame (unsupported / never hooked). */
export function hasStats(frames, layer) {
  for (let i = frames.length - 1; i >= 0; i--) if (frames[i].layers?.[layer]) return true;
  return false;
}

/** Loss series [{x: step, y}] from frames (y null where missing / non-finite). */
export function lossPoints(frames) {
  return frames.map((f) => ({ x: f.step, y: isNum(f.loss) ? f.loss : null }));
}

/**
 * Min/max envelope of points per horizontal pixel bucket for sparklines: returns [{x, lo, hi}] with at
 * most `width` entries; gaps (no finite y) are skipped.
 */
export function envelope(points, width) {
  const n = points.length;
  if (!n) return [];
  const g = Math.max(1, Math.ceil(n / Math.max(1, width)));
  const out = [];
  for (let i = 0; i < n; i += g) {
    let lo = Infinity, hi = -Infinity, x = points[i].x;
    for (let k = i; k < Math.min(n, i + g); k++) {
      const y = points[k].y;
      if (!isNum(y)) continue;
      if (y < lo) lo = y;
      if (y > hi) hi = y;
    }
    if (hi >= lo) out.push({ x, lo, hi });
  }
  return out;
}

export const fmtShape = (s) => (Array.isArray(s) && s.length ? `[${s.join('×')}]` : '—');

export function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/**
 * Training throughput in steps/s at frame index `upto`, from the wall time `t` (seconds) and `step` of
 * the last `window` frames up to it. null when it cannot be computed (fewer than two frames with a
 * finite t, or no positive elapsed time / step advance).
 */
export function throughput(frames, upto = frames.length - 1, window = 10) {
  const end = Math.min(upto, frames.length - 1);
  const pts = [];
  for (let i = Math.max(0, end - window + 1); i <= end; i++) {
    const f = frames[i];
    if (Number.isFinite(f?.t) && Number.isFinite(f?.step)) pts.push(f);
  }
  if (pts.length < 2) return null;
  const a = pts[0], b = pts[pts.length - 1];
  const dt = b.t - a.t, ds = b.step - a.step;
  return dt > 0 && ds > 0 ? ds / dt : null;
}

const MIN_OVERLAP = 0.6;     // fraction of the shorter sample two windows must share to count as one

/** Longest k such that the last k characters of a equal the first k of b. */
function suffixPrefix(a, b) {
  for (let k = Math.min(a.length, b.length); k > 0; k--) if (a.endsWith(b.slice(0, k))) return k;
  return 0;
}

/** True when two top-k samples show the same input: equal, or overlapping text windows (substring or shift). */
export function sameSample(x, y) {
  if (typeof x === 'string' && typeof y === 'string') {
    if (x === y) return true;
    const n = Math.min(x.length, y.length);
    if (!n) return false;
    if (x.includes(y) || y.includes(x)) return true;
    return Math.max(suffixPrefix(x, y), suffixPrefix(y, x)) >= MIN_OVERLAP * n;
  }
  if (x && y && typeof x === 'object' && typeof y === 'object') return JSON.stringify(x) === JSON.stringify(y);
  return false;
}

/** Top-k entries sorted by value (descending) with near-duplicate samples collapsed onto the highest one. */
export function dedupTopk(entries) {
  const sorted = [...(entries ?? [])].sort((a, b) => (b?.value ?? -Infinity) - (a?.value ?? -Infinity));
  const out = [];
  for (const e of sorted) if (!out.some((k) => sameSample(k.sample, e.sample))) out.push(e);
  return out;
}
