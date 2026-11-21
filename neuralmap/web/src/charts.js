// Scientific 2D charts on <canvas>, MATLAB-style: box on, inward ticks mirrored on all four sides, light
// grid in both directions, 3-6 "nice" ticks, tick and axis labels typeset in Computer Modern (KaTeX fonts)
// with inline maths ($...$, see parseMath). devicePixelRatio-aware and pixel-snapped. Every chart draws
// once per call (no animation loop) and returns a mapping {plot, x(v), y(v)} so a cheap overlay (cursor
// line) can be drawn on top without redrawing the data. Colours follow the active theme (theme.js);
// continuous values use viridis. The pure helpers (ticks, formatting, ramp, parseMath) are node-tested.

import { decodeB64Into } from './b64.js';
import { onTheme, viridis, withAlpha, UI_FONT, MATH_FONT, MATH_ITALIC_FONT } from './theme.js';

/** Chart style; colours are re-derived from the theme tokens on every theme change. */
export const STYLE = {
  font: `11px ${MATH_FONT}`,          // tick labels (Computer Modern)
  small: `11px ${UI_FONT}`,           // legends, notes (UI type)
  titlePx: 12,                        // axis titles (maths-capable)
  margin: { l: 50, r: 12, t: 10, b: 34 },
};
onTheme((t) => Object.assign(STYLE, {
  bg: t.bg,
  tick: t.ink,                        // MATLAB: tick labels in the axis colour
  title: t.ink,
  axis: t.ink,
  grid: t.grid,
  empty: t.ink2,
  cursor: t.accent,
  band: withAlpha(t.accent, 0.10),
  bandEdge: withAlpha(t.accent, 0.55),
  bandText: t.accent,
  series: t.categorical,
  ink: t.ink,
  ink2: t.ink2,
  dead: t.dead,
  alert: t.alert,
  hatch: t.grid,
}));

// ------------------------------------------------------------------------------------------------
// inline maths for canvas labels: 'text $maths$ text'
// ------------------------------------------------------------------------------------------------

const MACROS = {
  '|': '‖', Vert: '‖', nabla: '∇', langle: '⟨', rangle: '⟩', Delta: 'Δ', Sigma: 'Σ', cdot: '·', times: '×',
  le: '≤', ge: '≥', in: '∈', infty: '∞', partial: '∂', log: 'log', exp: 'exp', ',': ' ',
  mu: 'μ', sigma: 'σ', rho: 'ρ', alpha: 'α', beta: 'β', eta: 'η', lambda: 'λ', theta: 'θ',
};
const ITALIC_MACROS = new Set(['mu', 'sigma', 'rho', 'alpha', 'beta', 'eta', 'lambda', 'theta']);

function mathRuns(src, shift, out) {
  let i = 0;
  const push = (t, f, s = shift) => out.push({ t, f, s });
  const group = () => {                         // argument of _ / ^ : {...} | \cmd | one char
    if (src[i] === '{') {
      let depth = 1, j = i + 1;
      while (j < src.length && depth) { if (src[j] === '{') depth++; else if (src[j] === '}') depth--; j++; }
      const g = src.slice(i + 1, j - 1);
      i = j;
      return g;
    }
    if (src[i] === '\\') {
      let j = i + 1;
      if (/[A-Za-z]/.test(src[j] ?? '')) while (/[A-Za-z]/.test(src[j] ?? '')) j++; else j++;
      const g = src.slice(i, j);
      i = j;
      return g;
    }
    return src[i++] ?? '';
  };
  while (i < src.length) {
    const c = src[i];
    if (c === '\\') {
      let j = i + 1;
      if (/[A-Za-z]/.test(src[j] ?? '')) while (/[A-Za-z]/.test(src[j] ?? '')) j++; else j++;
      const name = src.slice(i + 1, j);
      i = j;
      if (name === 'text') { push(group(), 'main'); continue; }
      push(MACROS[name] ?? name, ITALIC_MACROS.has(name) ? 'math' : 'main');
    } else if (c === '_' || c === '^') {
      i++;
      mathRuns(group(), c === '_' ? -1 : 1, out);
    } else if (c === ' ') {
      i++;
    } else if (/[A-Za-z]/.test(c)) {
      push(c, 'math'); i++;
    } else {
      push(c === '-' ? '−' : c, 'main'); i++;
    }
  }
  return out;
}

/**
 * Parse a label with inline TeX-like maths into styled runs [{t, f: 'main'|'math', s: -1|0|1}] (f: upright
 * Computer Modern or maths italic; s: subscript / baseline / superscript). Text outside $...$ is upright;
 * a hyphen before a digit becomes a true minus sign. Adjacent runs with the same style are merged.
 */
export function parseMath(str) {
  const raw = [];
  String(str ?? '').split('$').forEach((seg, k) => {
    if (!seg) return;
    if (k % 2 === 0) raw.push({ t: seg.replace(/(^|[\s(])-(?=\d)/g, '$1−'), f: 'main', s: 0 });
    else mathRuns(seg, 0, raw);
  });
  const out = [];
  for (const r of raw) {
    const last = out[out.length - 1];
    if (last && last.f === r.f && last.s === r.s) last.t += r.t; else out.push({ ...r });
  }
  return out;
}

const runFont = (r, px) => `${r.f === 'math' ? 'italic ' : ''}${r.s ? Math.round(px * 0.72) : px}px ${r.f === 'math' ? MATH_ITALIC_FONT : MATH_FONT}`;

/** Width (CSS px) of a parsed label at size px. */
export function measureMath(ctx, str, px) {
  let w = 0;
  for (const r of parseMath(str)) { ctx.font = runFont(r, px); w += ctx.measureText(r.t).width; }
  return w;
}

/** Draw a label with inline maths; align 'left' | 'center' | 'right' about x; y on the current baseline mode. */
export function drawMath(ctx, str, x, y, { px = STYLE.titlePx, align = 'left', color = STYLE.title } = {}) {
  const runs = parseMath(str);
  const w = measureMath(ctx, str, px);
  let cx = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
  const saved = ctx.textAlign;
  ctx.textAlign = 'left';
  ctx.fillStyle = color;
  for (const r of runs) {
    ctx.font = runFont(r, px);
    ctx.fillText(r.t, cx, y + (r.s < 0 ? px * 0.26 : r.s > 0 ? -px * 0.38 : 0));
    cx += ctx.measureText(r.t).width;
  }
  ctx.textAlign = saved;
  return w;
}

// ------------------------------------------------------------------------------------------------
// pure helpers
// ------------------------------------------------------------------------------------------------

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const NICE = [1, 2, 5];
const clean = (v) => Number(v.toPrecision(12));        // strip float noise from i*step products

/** Smallest "nice" number (1, 2, 5 x 10^k) >= raw. */
export function niceStep(raw) {
  if (!(raw > 0) || !Number.isFinite(raw)) return 1;
  const e = Math.floor(Math.log10(raw));
  const mag = 10 ** e;
  const f = raw / mag;
  for (const n of NICE) if (f <= n * (1 + 1e-9)) return clean(n * mag);
  return clean(10 * mag);
}

function stepNeighbour(step, dir) {       // next larger (dir=+1) or smaller (dir=-1) nice step
  const e = Math.floor(Math.log10(step) + 1e-9);
  const mag = 10 ** e;
  const i = NICE.findIndex((n) => Math.abs(n * mag - step) < step * 1e-6);
  if (dir > 0) return clean(i === NICE.length - 1 ? 10 * mag : NICE[i + 1] * mag);
  return clean(i === 0 ? 5 * mag / 10 : NICE[i - 1] * mag);
}

/**
 * Nice linear ticks covering [lo, hi]: 3-6 ticks (aiming for `target`), domain expanded to the outer
 * ticks. Degenerate ranges are padded. Returns null for non-finite input.
 */
export function niceTicks(lo, hi, target = 5) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
  if (lo > hi) [lo, hi] = [hi, lo];
  if (hi - lo < 1e-12 * Math.max(1, Math.abs(hi))) {
    const pad = lo === 0 ? 1 : Math.abs(lo) * 0.1;
    lo -= pad; hi += pad;
  }
  let step = niceStep((hi - lo) / (target - 1));
  const count = (s) => Math.round(Math.ceil(hi / s - 1e-9) - Math.floor(lo / s + 1e-9)) + 1;
  for (let k = 0; k < 12 && count(step) > 6; k++) step = stepNeighbour(step, +1);
  for (let k = 0; k < 12 && count(step) < 3; k++) step = stepNeighbour(step, -1);
  const a = Math.floor(lo / step + 1e-9) * step;
  const n = count(step);
  const ticks = Array.from({ length: n }, (_, i) => clean(a + i * step));
  return { ticks, lo: ticks[0], hi: ticks[n - 1], step };
}

/** Ticks inside a fixed domain [lo, hi] (domain not expanded). */
export function ticksWithin(lo, hi, target = 5) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
  if (lo > hi) [lo, hi] = [hi, lo];
  if (hi - lo < 1e-12 * Math.max(1, Math.abs(hi))) return niceTicks(lo, hi, target);
  const eps = 1e-9 * (hi - lo);
  const inside = (step) => {
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + eps; v += step) out.push(clean(v));
    return out;
  };
  // start from the usual step; the outer nice ticks may fall just outside a fixed domain, so refine
  // the step until >= 3 ticks remain inside (or coarsen if there are too many)
  let step = niceStep((hi - lo) / (target - 1));
  let ticks = inside(step);
  for (let k = 0; k < 12 && ticks.length > 6; k++) ticks = inside((step = stepNeighbour(step, +1)));
  for (let k = 0; k < 12 && ticks.length < 3; k++) ticks = inside((step = stepNeighbour(step, -1)));
  return { ticks, lo, hi, step };
}

/** Decade ticks for a log axis covering [lo, hi] (both > 0): at most 5 ticks, domain = whole decades. */
export function logTicks(lo, hi) {
  if (!(lo > 0) || !(hi > 0) || !Number.isFinite(lo) || !Number.isFinite(hi)) return null;
  if (lo > hi) [lo, hi] = [hi, lo];
  const e0 = Math.floor(Math.log10(lo) + 1e-9);
  let e1 = Math.ceil(Math.log10(hi) - 1e-9);
  if (e1 <= e0) e1 = e0 + 1;
  const every = Math.max(1, Math.ceil((e1 - e0) / 4));
  const exps = [];
  for (let e = e0; ; e += every) { exps.push(e); if (e >= e1) break; }
  return { ticks: exps.map((e) => 10 ** e), exps, lo: 10 ** exps[0], hi: 10 ** exps[exps.length - 1] };
}

/** Pad a degenerate (single-value) domain so a scale can be built: [v, v] -> [v - 1, v + 1]. */
export function padDomain(lo, hi) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
  if (lo > hi) [lo, hi] = [hi, lo];
  return hi > lo ? [lo, hi] : [lo - 1, hi + 1];
}

/**
 * Data extent of line-chart series. On a log axis, finite values <= 0 (an exactly-zero gradient of a dead
 * layer is the typical case) cannot be placed, but they ARE data: they are counted in `floor` and drawn
 * as markers on the axis floor, never confused with missing values (null / NaN), which are skipped.
 * -> {xlo, xhi, ylo, yhi, n (plottable), floor (log-axis values <= 0)}
 */
export function seriesExtent(series, logY = false) {
  let xlo = Infinity, xhi = -Infinity, ylo = Infinity, yhi = -Infinity, n = 0, floor = 0;
  for (const s of series ?? []) {
    for (const p of s.points ?? []) {
      if (!isNum(p.x)) continue;
      if (p.x < xlo) xlo = p.x;
      if (p.x > xhi) xhi = p.x;
      if (!isNum(p.y)) continue;
      if (logY && p.y <= 0) { floor++; continue; }
      n++;
      if (p.y < ylo) ylo = p.y;
      if (p.y > yhi) yhi = p.y;
    }
  }
  return { xlo, xhi, ylo, yhi, n, floor };
}

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
export const superscript = (n) => String(n).split('').map((c) => SUP[c] ?? c).join('');

/** 10^e as a typeset axis label: '$10^{-4}$' (1 and 10 plain). */
export const fmtPow10Tex = (e) => (e === 0 ? '1' : e === 1 ? '10' : `$10^{${e}}$`);

/** 10^e as a label: 1, 10, 10², 10⁻⁴ ... */
export function fmtPow10(e) {
  if (e === 0) return '1';
  if (e === 1) return '10';
  return `10${superscript(e)}`;
}

/** Linear tick label with the precision implied by the tick step. */
export function fmtTick(v, step) {
  if (v === 0 || Math.abs(v) < Math.abs(step) * 1e-9) return '0';
  const a = Math.abs(v);
  if (a >= 1e4 && Number.isInteger(v)) {
    if (v % 1e6 === 0) return `${v / 1e6}M`;
    if (v % 1e3 === 0) return `${v / 1e3}k`;
    return (v / 1e3).toFixed(Math.max(0, -Math.floor(Math.log10(step / 1e3) + 1e-9))) + 'k';
  }
  if (a < 1e-3 || a >= 1e6) {
    const [m, ex] = v.toExponential(1).split('e');
    return `${m.replace(/\.0$/, '')}e${Number(ex)}`;
  }
  const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return v.toFixed(Math.min(dec, 6));
}

/** Readout number: 4 significant digits, scientific for very small/large magnitudes, '—' for missing. */
export function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e5) return v.toExponential(Math.max(0, digits - 1)).replace('e+', 'e');
  return String(Number(v.toPrecision(digits)));
}

// Continuous colour map shared by heatmaps, thumbnails, unit bars and colourbars: viridis (theme.js),
// identical in both themes and luminance-monotone, so brightness alone orders the values.
export const rampRGB = (t) => viridis(t);
const LUT = new Uint8ClampedArray(256 * 3);
for (let i = 0; i < 256; i++) LUT.set(rampRGB(i / 255), i * 3);
export const rampCss = (t) => `rgb(${rampRGB(t).join(',')})`;

// ------------------------------------------------------------------------------------------------
// canvas plumbing
// ------------------------------------------------------------------------------------------------

/** Size the backing store to the element's CSS box x devicePixelRatio; returns a cleared 2D context in CSS px. */
export function prepCanvas(canvas) {
  const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
  const w = Math.max(1, canvas.clientWidth || 300);
  const h = Math.max(1, canvas.clientHeight || 120);
  const W = Math.round(w * dpr), H = Math.round(h * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = STYLE.font;
  ctx.textBaseline = 'middle';
  return { ctx, w, h, dpr };
}

// Pixel-snap a coordinate so a 1-CSS-px line lands on whole device pixels.
const snapper = (dpr) => {
  const lw = Math.max(1, Math.round(dpr));
  const off = lw % 2 ? 0.5 : 0;
  return (v) => (Math.round(v * dpr - off) + off) / dpr;
};

function scaleLinear(d0, d1, r0, r1) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  return (v) => r0 + (v - d0) * k;
}
function scaleLog(d0, d1, r0, r1) {
  const l0 = Math.log10(d0), l1 = Math.log10(d1);
  const k = l1 === l0 ? 0 : (r1 - r0) / (l1 - l0);
  return (v) => r0 + (Math.log10(v) - l0) * k;
}

function plotRect(w, h, m) {
  return { x: m.l, y: m.t, w: Math.max(10, w - m.l - m.r), h: Math.max(10, h - m.t - m.b) };
}

/** Tick label: maths labels ($...$) are typeset, plain numbers get a true minus sign. */
function tickLabel(ctx, s, x, y, align) {
  if (s.includes('$')) return drawMath(ctx, s, x, y, { px: 11, align, color: STYLE.tick });
  ctx.textAlign = align;
  ctx.fillText(s.replace(/^-/, '−'), x, y);
  return ctx.measureText(s).width;
}
const tickWidth = (ctx, s) => (s.includes('$') ? measureMath(ctx, s, 11) : ctx.measureText(s).width);

/** MATLAB axes: light grid (x and y), box on, inward ticks mirrored on all sides, tick labels and axis
 *  titles in Computer Modern. Draws the grid first so data can sit between grid and box (call with
 *  `layer: 'grid'` then `layer: 'box'`), or both at once (default). */
function drawAxes(ctx, dpr, plot, { xt, yt, x, y, xLabel, yLabel, yFmt, xFmt, layer = 'all' }) {
  const S = snapper(dpr);
  const lw = Math.max(1, Math.round(dpr)) / dpr;
  ctx.lineWidth = lw;
  const x0 = plot.x, x1 = plot.x + plot.w, y0 = plot.y, y1 = plot.y + plot.h;
  const inX = (px) => px >= x0 - 0.5 && px <= x1 + 0.5;
  const inY = (py) => py >= y0 - 0.5 && py <= y1 + 0.5;
  if (layer !== 'box') {
    ctx.strokeStyle = STYLE.grid;
    ctx.beginPath();
    for (const v of yt ?? []) {
      const py = S(y(v));
      if (!inY(py) || Math.abs(py - S(y1)) < 1 || Math.abs(py - S(y0)) < 1) continue;
      ctx.moveTo(x0, py); ctx.lineTo(x1, py);
    }
    for (const v of xt ?? []) {
      const px = S(x(v));
      if (!inX(px) || Math.abs(px - S(x0)) < 1 || Math.abs(px - S(x1)) < 1) continue;
      ctx.moveTo(px, y0); ctx.lineTo(px, y1);
    }
    ctx.stroke();
    if (layer === 'grid') return;
  }
  // box + inward ticks (bottom/left mirrored top/right)
  const T = 4;
  ctx.strokeStyle = STYLE.axis;
  ctx.beginPath();
  ctx.rect(S(x0), S(y0), S(x1) - S(x0), S(y1) - S(y0));
  for (const v of yt ?? []) {
    const py = S(y(v));
    if (!inY(py)) continue;
    ctx.moveTo(S(x0), py); ctx.lineTo(S(x0) + T, py);
    ctx.moveTo(S(x1), py); ctx.lineTo(S(x1) - T, py);
  }
  for (const v of xt ?? []) {
    const px = S(x(v));
    if (!inX(px)) continue;
    ctx.moveTo(px, S(y1)); ctx.lineTo(px, S(y1) - T);
    ctx.moveTo(px, S(y0)); ctx.lineTo(px, S(y0) + T);
  }
  ctx.stroke();
  // tick labels
  ctx.fillStyle = STYLE.tick;
  ctx.font = STYLE.font;
  ctx.textBaseline = 'middle';
  for (const v of yt ?? []) { const py = y(v); if (inY(py)) { ctx.font = STYLE.font; ctx.fillStyle = STYLE.tick; tickLabel(ctx, yFmt(v), x0 - 5, py, 'right'); } }
  ctx.textBaseline = 'top';
  let lastRight = -Infinity;
  const xs = xt ?? [];
  xs.forEach((v, i) => {
    const px = x(v);
    if (!inX(px)) return;
    const s = xFmt(v);
    ctx.font = STYLE.font;
    ctx.fillStyle = STYLE.tick;
    const tw = tickWidth(ctx, s);
    // the last label may hang past the plot into the right margin, but never past the canvas edge
    const ax = i === xs.length - 1 ? Math.min(px, (ctx.canvas.clientWidth || x1 + 12) - 1 - tw / 2) : px;
    if (ax - tw / 2 < lastRight + 6) return;                  // never overlap labels
    tickLabel(ctx, s, ax, y1 + 5, 'center');
    lastRight = ax + tw / 2;
  });
  // titles
  ctx.textBaseline = 'alphabetic';
  if (xLabel) drawMath(ctx, xLabel, x0 + plot.w / 2, (ctx.canvas.clientHeight || y1 + 30) - 4, { align: 'center' });
  if (yLabel) {
    ctx.save();
    ctx.translate(13, y0 + plot.h / 2);
    ctx.rotate(-Math.PI / 2);
    drawMath(ctx, yLabel, 0, 0, { align: 'center' });
    ctx.restore();
  }
  ctx.font = STYLE.font;
}

function drawEmpty(ctx, plot, message) {
  ctx.fillStyle = STYLE.empty;
  ctx.font = STYLE.small;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(message, plot.x + plot.w / 2, plot.y + plot.h / 2);
}

// ------------------------------------------------------------------------------------------------
// charts
// ------------------------------------------------------------------------------------------------

/**
 * Line chart. series: [{points:[{x,y}], color, label}] where y null/NaN (or <= 0 on a log axis) breaks
 * the line. Options: xLabel, yLabel, logY, band [lo,hi] (shaded, labelled bandLabel), xDomain, yDomain
 * (fixed), empty (message when nothing is plottable). Returns {plot, x, y} or a mapping with ok=false.
 */
export function lineChart(canvas, series, {
  xLabel = '', yLabel = '', logY = false, band = null, bandLabel = 'typical',
  xDomain = null, yDomain = null, empty = 'NO DATA', margin = STYLE.margin, legend = true,
} = {}) {
  const { ctx, w, h, dpr } = prepCanvas(canvas);
  const named = (series ?? []).filter((s) => s.label);
  const showLegend = legend && named.length > 1;
  const plot = plotRect(w, h, showLegend ? { ...margin, t: margin.t + 12 } : margin);   // legend strip above the plot
  const ok = (v) => isNum(v) && (!logY || v > 0);
  let { xlo, xhi, ylo, yhi, n, floor } = seriesExtent(series, logY);
  if (xDomain && isNum(xDomain[0]) && isNum(xDomain[1])) [xlo, xhi] = xDomain;
  const xd = padDomain(xlo, xhi);
  const haveX = !!xd;
  if (haveX) [xlo, xhi] = xd;
  const xt = haveX ? ticksWithin(xlo, xhi, 5) : null;
  const x = haveX ? scaleLinear(xlo, xhi, plot.x, plot.x + plot.w) : () => NaN;

  if (!n && floor) {
    // log axis, every recorded value is <= 0: a real measurement (e.g. a dead layer's zero gradient)
    if (band) { ylo = band[0]; yhi = band[1]; } else if (yDomain) [ylo, yhi] = yDomain; else { ylo = 1e-8; yhi = 1; }
  }
  if (!n && !floor) {
    // skeleton: x axis only (still aligned with the sibling charts) + explicit message
    const yt0 = yDomain ? ticksWithin(yDomain[0], yDomain[1], 3) : null;
    const y0 = yDomain ? scaleLinear(yDomain[0], yDomain[1], plot.y + plot.h, plot.y) : () => NaN;
    drawAxes(ctx, dpr, plot, { xt: xt?.ticks, yt: yt0?.ticks, x, y: y0, xLabel, yLabel,
      xFmt: (v) => fmtTick(v, xt?.step ?? 1), yFmt: (v) => fmtTick(v, yt0?.step ?? 1) });
    drawEmpty(ctx, plot, empty);
    return { ok: false, plot, x, y: y0, dpr };
  }

  let y, yt, yFmt;
  if (logY) {
    let lo = ylo, hi = yhi;
    if (band) { lo = Math.min(lo, band[0]); hi = Math.max(hi, band[1]); }
    if (yDomain) [lo, hi] = yDomain;
    const lt = logTicks(lo, hi);
    const ly = scaleLog(lt.lo, lt.hi, plot.y + plot.h, plot.y);
    const yFloor = plot.y + plot.h - 3;               // values <= 0 sit on the axis floor (markers only)
    y = (v) => (v > 0 ? ly(v) : isNum(v) ? yFloor : NaN);
    yt = n ? lt.ticks : [];                           // all-zero data: decades would be invented, show none
    const ex = new Map(lt.ticks.map((t, i) => [t, lt.exps[i]]));
    yFmt = (v) => fmtPow10Tex(ex.get(v));
  } else {
    let t;
    if (yDomain) t = ticksWithin(yDomain[0], yDomain[1], 5);
    else {
      let lo = ylo, hi = yhi;
      if (band) { lo = Math.min(lo, band[0]); hi = Math.max(hi, band[1]); }
      t = niceTicks(lo, hi, 5);
    }
    y = scaleLinear(t.lo, t.hi, plot.y + plot.h, plot.y);
    yt = t.ticks;
    yFmt = (v) => fmtTick(v, t.step);
  }

  const axes = { xt: xt?.ticks, yt, x, y, xLabel, yLabel, yFmt, xFmt: (v) => fmtTick(v, xt?.step ?? 1) };
  drawAxes(ctx, dpr, plot, { ...axes, layer: 'grid' });
  if (band) {
    const top = Math.max(plot.y, y(band[1])), bot = Math.min(plot.y + plot.h, y(band[0]));
    if (bot > top) {
      ctx.fillStyle = STYLE.band;
      ctx.fillRect(plot.x, top, plot.w, bot - top);
      const S = snapper(dpr);
      ctx.strokeStyle = STYLE.bandEdge;
      ctx.lineWidth = Math.max(1, Math.round(dpr)) / dpr;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      for (const yy of [top, bot]) { ctx.moveTo(plot.x, S(yy)); ctx.lineTo(plot.x + plot.w, S(yy)); }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = STYLE.bandText;
      ctx.font = STYLE.small;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';                  // bottom corner: the data rarely sits at the band floor
      ctx.fillText(bandLabel, plot.x + plot.w - 4, bot - 2);
    }
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(plot.x, plot.y - 1, plot.w + 1, plot.h + 2);
  ctx.clip();
  ctx.lineJoin = 'round';
  for (const s of series ?? []) {
    const pts = s.points ?? [];
    ctx.strokeStyle = s.color ?? STYLE.series[0];
    ctx.fillStyle = s.color ?? STYLE.series[0];
    ctx.lineWidth = s.width ?? 1.25;
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (!isNum(p.x) || !ok(p.y)) { pen = false; continue; }
      const px = x(p.x), py = y(p.y);
      if (!pen) {
        ctx.moveTo(px, py);
        const nx = pts[i + 1];
        if (!nx || !ok(nx.y)) ctx.fillRect(px - 1.25, py - 1.25, 2.5, 2.5);   // isolated sample: a dot
      } else ctx.lineTo(px, py);
      pen = true;
    }
    ctx.stroke();
    if (floor) {
      // values <= 0 on the log axis: hollow down-triangles on the floor, one per recorded zero
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const p of pts) {
        if (!isNum(p.x) || !isNum(p.y) || p.y > 0) continue;
        const px = x(p.x), py = plot.y + plot.h - 3;
        ctx.moveTo(px - 2.5, py - 2.5); ctx.lineTo(px + 2.5, py - 2.5); ctx.lineTo(px, py + 1.5); ctx.closePath();
      }
      ctx.stroke();
    }
  }
  ctx.restore();
  drawAxes(ctx, dpr, plot, { ...axes, layer: 'box' });

  if (floor) {
    // key: the same hollow triangle as the floor markers, then the explanation
    const kx = plot.x + 8, ky = plot.y + 8;
    ctx.strokeStyle = STYLE.tick;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(kx - 2.5, ky - 2.5); ctx.lineTo(kx + 2.5, ky - 2.5); ctx.lineTo(kx, ky + 1.5); ctx.closePath();
    ctx.stroke();
    ctx.font = STYLE.small;
    ctx.fillStyle = STYLE.tick;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(n ? `= 0 at ${floor} step${floor === 1 ? '' : 's'} (not representable on a log axis)`
      : `all ${floor} recorded value${floor === 1 ? '' : 's'} = 0 (drawn on the axis floor)`, kx + 6, ky - 0.5);
  }

  if (showLegend) {
    ctx.font = STYLE.small;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    let lx = plot.x + plot.w;
    const ly = plot.y - 10;
    for (const s of [...named].reverse()) {
      const tw = ctx.measureText(s.label).width;
      lx -= tw;
      ctx.fillStyle = STYLE.tick;
      ctx.fillText(s.label, lx, ly);
      lx -= 14;
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, ly - 0.75, 10, 1.5);
      lx -= 10;
    }
  }
  return { ok: true, plot, x, y, dpr, floor };
}

/**
 * Heatmap of `matrix` (rows x cols; row 0 at the bottom; null cells left empty). Options: xEdges
 * (cols+1, data units), yEdges (rows+1), xLabel, yLabel, colorbarLabel, vmin, vmax. Cells are placed
 * by their edges, so irregular step spacing is drawn truthfully.
 */
export function heatmap(canvas, matrix, {
  xLabel = '', yLabel = '', colorbarLabel = '', vmin = 0, vmax = null, xEdges = null, yEdges = null,
  xDomain = null, empty = 'NO DATA', ramp = 'blue->yellow',
} = {}) {
  void ramp;                                        // a single ramp is used project-wide
  const { ctx, w, h, dpr } = prepCanvas(canvas);
  const m = { ...STYLE.margin, r: 58 };
  const plot = plotRect(w, h, m);
  const rows = matrix?.length ?? 0, cols = rows ? matrix[0].length : 0;
  let hi = vmax;
  if (hi === null) { hi = -Infinity; for (const r of matrix ?? []) for (const v of r) if (isNum(v) && v > hi) hi = v; }
  const xe = xEdges ?? Array.from({ length: cols + 1 }, (_, i) => i);
  const ye = yEdges ?? Array.from({ length: rows + 1 }, (_, i) => i);
  // a single recorded frame gives xDomain [s, s]: widen to its column (or pad) instead of drawing nothing
  let [xlo, xhi] = xDomain ?? [xe[0], xe[cols] ?? 1];
  if (isNum(xlo) && isNum(xhi) && !(xhi > xlo)) {
    const a = xe[0], b = xe[cols];
    [xlo, xhi] = isNum(a) && isNum(b) && b > a && a <= xlo && b >= xhi ? [a, b] : padDomain(xlo, xhi);
  }
  const xt = isNum(xlo) && isNum(xhi) && xhi > xlo ? ticksWithin(xlo, xhi, 5) : null;
  const x = xt ? scaleLinear(xlo, xhi, plot.x, plot.x + plot.w) : () => NaN;
  if (!rows || !cols || !isNum(hi) || !isNum(ye[0])) {
    drawAxes(ctx, dpr, plot, { xt: xt?.ticks, yt: null, x, y: () => NaN, xLabel, yLabel,
      xFmt: (v) => fmtTick(v, xt?.step ?? 1), yFmt: String });
    drawEmpty(ctx, plot, empty);
    return { ok: false, plot, x, dpr };
  }
  if (!(hi > vmin)) hi = vmin + 1;
  const ylo = ye[0], yhi = ye[rows];
  const yt = ticksWithin(ylo, yhi, 5);
  const y = scaleLinear(ylo, yhi, plot.y + plot.h, plot.y);
  const snap = (v) => Math.round(v * dpr) / dpr;    // shared cell edges: no hairline seams
  const span = hi - vmin;
  ctx.save();
  ctx.beginPath();
  ctx.rect(plot.x, plot.y, plot.w, plot.h);
  ctx.clip();                                       // edge columns extend half a step beyond the domain
  for (let c = 0; c < cols; c++) {
    const xa = snap(x(xe[c])), xb = snap(x(xe[c + 1]));
    if (xb <= xa) continue;
    for (let r = 0; r < rows; r++) {
      const v = matrix[r][c];
      if (!isNum(v)) continue;
      const k = Math.max(0, Math.min(255, Math.round(((v - vmin) / span) * 255))) * 3;
      ctx.fillStyle = `rgb(${LUT[k]},${LUT[k + 1]},${LUT[k + 2]})`;
      const ya = snap(y(ye[r + 1])), yb = snap(y(ye[r]));
      ctx.fillRect(xa, ya, xb - xa, yb - ya);
    }
  }
  ctx.restore();
  drawAxes(ctx, dpr, plot, { xt: xt?.ticks, yt: yt?.ticks, x, y, xLabel, yLabel, layer: 'box',
    xFmt: (v) => fmtTick(v, xt?.step ?? 1), yFmt: (v) => fmtTick(v, yt?.step ?? 1) });

  // colourbar
  const cb = { x: plot.x + plot.w + 10, y: plot.y, w: 7, h: plot.h };
  for (let i = 0; i < cb.h; i++) {
    const t = 1 - i / Math.max(1, cb.h - 1);
    ctx.fillStyle = rampCss(t);
    ctx.fillRect(cb.x, cb.y + i, cb.w, 1.02);
  }
  ctx.strokeStyle = STYLE.axis;
  ctx.lineWidth = Math.max(1, Math.round(dpr)) / dpr;
  const S = snapper(dpr);
  ctx.strokeRect(S(cb.x), S(cb.y), cb.w, cb.h);
  const ct = ticksWithin(vmin, hi, 3);
  const cy = scaleLinear(vmin, hi, cb.y + cb.h, cb.y);
  ctx.fillStyle = STYLE.tick;
  ctx.font = STYLE.font;
  ctx.textBaseline = 'middle';
  ctx.beginPath();
  for (const v of ct?.ticks ?? []) {
    const py = S(cy(v));
    ctx.moveTo(cb.x + cb.w, py); ctx.lineTo(cb.x + cb.w - 2, py);
    tickLabel(ctx, fmtTick(v, ct.step), cb.x + cb.w + 4, cy(v), 'left');
  }
  ctx.stroke();
  if (colorbarLabel) {
    ctx.save();
    ctx.translate(w - 5, cb.y + cb.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'alphabetic';
    drawMath(ctx, colorbarLabel, 0, 0, { align: 'center' });
    ctx.restore();
  }
  return { ok: true, plot, x, y, dpr };
}

/** Histogram of `counts` over bin `edges` (len counts+1): filled steps, dashed zero line when in range. */
export function histogram(canvas, counts, edges, { xLabel = '', yLabel = '', empty = 'NO DATA' } = {}) {
  const { ctx, w, h, dpr } = prepCanvas(canvas);
  const plot = plotRect(w, h, STYLE.margin);
  const valid = Array.isArray(counts) && Array.isArray(edges) && counts.length && edges.length === counts.length + 1
    && edges.every(isNum) && counts.some((c) => isNum(c) && c > 0);
  if (!valid) {
    drawAxes(ctx, dpr, plot, { xt: null, yt: null, x: () => NaN, y: () => NaN, xLabel, yLabel, xFmt: String, yFmt: String });
    drawEmpty(ctx, plot, empty);
    return { ok: false, plot };
  }
  const xlo = edges[0], xhi = edges[edges.length - 1];
  const xt = ticksWithin(xlo, xhi, 5);
  const x = scaleLinear(xlo, xhi, plot.x, plot.x + plot.w);
  let cmax = 0;
  for (const c of counts) if (isNum(c) && c > cmax) cmax = c;
  const yt = niceTicks(0, cmax, 4);
  const y = scaleLinear(0, yt.hi, plot.y + plot.h, plot.y);
  const axes = { xt: xt.ticks, yt: yt.ticks, x, y, xLabel, yLabel,
    xFmt: (v) => fmtTick(v, xt.step), yFmt: (v) => fmtTick(v, yt.step) };
  drawAxes(ctx, dpr, plot, { ...axes, layer: 'grid' });
  // filled step outline
  ctx.beginPath();
  ctx.moveTo(x(edges[0]), y(0));
  counts.forEach((c, i) => {
    const v = isNum(c) ? c : 0;
    ctx.lineTo(x(edges[i]), y(v));
    ctx.lineTo(x(edges[i + 1]), y(v));
  });
  ctx.lineTo(x(edges[edges.length - 1]), y(0));
  ctx.closePath();
  ctx.fillStyle = withAlpha(STYLE.series[0], 0.35);
  ctx.fill();
  ctx.strokeStyle = STYLE.series[0];
  ctx.lineWidth = 1;
  ctx.stroke();
  if (xlo < 0 && xhi > 0) {
    const S = snapper(dpr);
    ctx.strokeStyle = STYLE.ink2;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(S(x(0)), plot.y); ctx.lineTo(S(x(0)), plot.y + plot.h);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  drawAxes(ctx, dpr, plot, { ...axes, layer: 'box' });
  return { ok: true, plot, x, y, dpr };
}

const TILE = new Uint8Array(256);
/** Draw a 16x16 uint8 base64 thumbnail through the ramp. The canvas backing store is 16x16; CSS
 *  `image-rendering: pixelated` upscales it nearest-neighbour. Returns false (and draws a hatch) if
 *  the payload is missing or malformed. */
export function patternTile(canvas, b64) {
  if (canvas.width !== 16 || canvas.height !== 16) { canvas.width = 16; canvas.height = 16; }
  const ctx = canvas.getContext('2d');
  const n = typeof b64 === 'string' ? decodeB64Into(b64, TILE) : 0;
  if (n !== 256) {
    ctx.fillStyle = STYLE.bg;
    ctx.fillRect(0, 0, 16, 16);
    ctx.fillStyle = STYLE.hatch;
    for (let i = -16; i < 16; i += 4) for (let k = 0; k < 16; k++) if (k + i >= 0 && k + i < 16) ctx.fillRect(k + i, k, 1, 1);
    return false;
  }
  const img = ctx.createImageData(16, 16);
  for (let i = 0; i < 256; i++) {
    const k = TILE[i] * 3;
    img.data[i * 4] = LUT[k]; img.data[i * 4 + 1] = LUT[k + 1]; img.data[i * 4 + 2] = LUT[k + 2]; img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return true;
}

/**
 * Overlay for a chart mapping: vertical cursor line at data x plus optional dots [{y, color}] on the
 * series. Cheap; called on every cursor move instead of redrawing the chart.
 */
export function cursorOverlay(canvas, map, xv, dots = []) {
  const { ctx, dpr } = prepCanvas(canvas);
  if (!map || !isNum(xv)) return;
  const px = map.x(xv);
  if (!isNum(px) || px < map.plot.x - 0.5 || px > map.plot.x + map.plot.w + 0.5) return;
  const S = snapper(dpr);
  ctx.strokeStyle = STYLE.cursor;
  ctx.globalAlpha = 0.85;
  ctx.lineWidth = Math.max(1, Math.round(dpr)) / dpr;
  ctx.beginPath();
  ctx.moveTo(S(px), map.plot.y);
  ctx.lineTo(S(px), map.plot.y + map.plot.h);
  ctx.stroke();
  ctx.globalAlpha = 1;
  for (const d of dots) {
    if (!isNum(d.y) || !map.y) continue;
    const py = map.y(d.y);
    if (!isNum(py)) continue;
    ctx.fillStyle = STYLE.bg;
    ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = d.color ?? STYLE.ink;
    ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill();
  }
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/** HTML for a label with inline maths ('text $maths$ text'): maths typeset by the vendored KaTeX when it is
 *  loaded (window.katex), otherwise shown as escaped source. Text is always escaped. */
export function texHtml(label) {
  const k = globalThis.katex;
  return String(label ?? '').split('$').map((seg, i) => {
    if (i % 2 === 0 || !seg) return esc(seg);
    if (!k?.renderToString) return esc(seg);
    try { return k.renderToString(seg, { throwOnError: false, output: 'html' }); } catch { return esc(seg); }
  }).join('');
}
