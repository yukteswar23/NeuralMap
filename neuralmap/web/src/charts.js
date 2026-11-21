// Scientific 2D charts on <canvas>: thin axes, 3-6 "nice" ticks, axis titles with units, faint horizontal
// gridlines only, devicePixelRatio-aware and pixel-snapped. Every chart draws once per call (no animation
// loop) and returns a mapping {plot, x(v), y(v)} so a cheap overlay (cursor line) can be drawn on top
// without redrawing the data. The pure helpers (ticks, formatting, ramp) are exported for node tests.

import { decodeB64Into } from './b64.js';

const FONT = '"JetBrains Mono", "SFMono-Regular", Consolas, monospace';

export const STYLE = {
  font: `10px ${FONT}`,
  small: `9px ${FONT}`,
  tick: '#8a8f9c',            // tick labels
  title: '#aeb4c4',           // axis titles
  axis: 'rgba(242,242,242,0.42)',
  grid: 'rgba(242,242,242,0.07)',
  empty: '#5d6270',
  cursor: '#f4e409',
  band: 'rgba(31,59,255,0.16)',
  bandEdge: 'rgba(110,130,255,0.55)',
  bandText: '#7d8fff',
  margin: { l: 52, r: 12, t: 10, b: 32 },
};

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

// Luminance-monotone blue -> yellow ramp shared by heatmaps, thumbnails and colourbars. It extends the
// 3D unit ramp (deep blue -> palette blue -> ice -> yellow) down to near-black so empty cells recede.
const RAMP_STOPS = [
  [0.00, [6, 8, 22]],
  [0.18, [18, 29, 111]],
  [0.45, [31, 59, 255]],
  [0.78, [173, 200, 255]],
  [1.00, [244, 228, 9]],
];
export function rampRGB(t) {
  if (!Number.isFinite(t)) t = 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  let i = 0;
  while (i < RAMP_STOPS.length - 2 && t > RAMP_STOPS[i + 1][0]) i++;
  const [t0, c0] = RAMP_STOPS[i], [t1, c1] = RAMP_STOPS[i + 1];
  const f = (t - t0) / (t1 - t0);
  return [0, 1, 2].map((k) => Math.round(c0[k] + (c1[k] - c0[k]) * f));
}
const LUT = new Uint8ClampedArray(256 * 3);
for (let i = 0; i < 256; i++) LUT.set(rampRGB(i / 255), i * 3);
export const rampCss = (t) => `rgb(${rampRGB(t).join(',')})`;
export const RAMP_GRADIENT = `linear-gradient(90deg, ${RAMP_STOPS.map(([t, c]) => `rgb(${c.join(',')}) ${t * 100}%`).join(', ')})`;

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

/** Axes: faint y gridlines, left + bottom hairlines, outward ticks, tick labels and axis titles. */
function drawAxes(ctx, dpr, plot, { xt, yt, x, y, xLabel, yLabel, yFmt, xFmt }) {
  const S = snapper(dpr);
  const lw = Math.max(1, Math.round(dpr)) / dpr;
  ctx.lineWidth = lw;
  const x0 = plot.x, x1 = plot.x + plot.w, y0 = plot.y, y1 = plot.y + plot.h;
  // gridlines (y only)
  ctx.strokeStyle = STYLE.grid;
  ctx.beginPath();
  for (const v of yt ?? []) {
    const py = S(y(v));
    if (py < y0 - 0.5 || py > y1 + 0.5 || Math.abs(py - S(y1)) < 0.5) continue;
    ctx.moveTo(x0, py); ctx.lineTo(x1, py);
  }
  ctx.stroke();
  // axis lines + ticks
  ctx.strokeStyle = STYLE.axis;
  ctx.beginPath();
  ctx.moveTo(S(x0), y0); ctx.lineTo(S(x0), S(y1)); ctx.lineTo(x1, S(y1));
  for (const v of yt ?? []) { const py = S(y(v)); if (py >= y0 - 0.5 && py <= y1 + 0.5) { ctx.moveTo(S(x0) - 3, py); ctx.lineTo(S(x0), py); } }
  for (const v of xt ?? []) { const px = S(x(v)); if (px >= x0 - 0.5 && px <= x1 + 0.5) { ctx.moveTo(px, S(y1)); ctx.lineTo(px, S(y1) + 3); } }
  ctx.stroke();
  // labels
  ctx.fillStyle = STYLE.tick;
  ctx.font = STYLE.font;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const v of yt ?? []) { const py = y(v); if (py >= y0 - 0.5 && py <= y1 + 0.5) ctx.fillText(yFmt(v), x0 - 5, py); }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  let lastRight = -Infinity;
  const xs = xt ?? [];
  xs.forEach((v, i) => {
    const px = x(v);
    if (px < x0 - 0.5 || px > x1 + 0.5) return;
    const s = xFmt(v);
    const tw = ctx.measureText(s).width;
    // the last label may hang past the plot into the right margin, but never past the canvas edge
    const ax = i === xs.length - 1 ? Math.min(px, (ctx.canvas.clientWidth || x1 + 12) - 1 - tw / 2) : px;
    if (ax - tw / 2 < lastRight + 6) return;                  // never overlap labels
    ctx.fillText(s, ax, y1 + 5);
    lastRight = ax + tw / 2;
  });
  // titles
  ctx.fillStyle = STYLE.title;
  if (xLabel) { ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(xLabel, x0 + plot.w / 2, (ctx.canvas.clientHeight || y1 + 30) - 2); }
  if (yLabel) {
    ctx.save();
    ctx.translate(10, y0 + plot.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
}

function drawEmpty(ctx, plot, message) {
  ctx.fillStyle = STYLE.empty;
  ctx.font = STYLE.font;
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
    yFmt = (v) => fmtPow10(ex.get(v));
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

  drawAxes(ctx, dpr, plot, { xt: xt?.ticks, yt, x, y, xLabel, yLabel, yFmt, xFmt: (v) => fmtTick(v, xt?.step ?? 1) });

  ctx.save();
  ctx.beginPath();
  ctx.rect(plot.x, plot.y - 1, plot.w + 1, plot.h + 2);
  ctx.clip();
  ctx.lineJoin = 'round';
  for (const s of series ?? []) {
    const pts = s.points ?? [];
    ctx.strokeStyle = s.color ?? '#f2f2f2';
    ctx.fillStyle = s.color ?? '#f2f2f2';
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
  drawAxes(ctx, dpr, plot, { xt: xt?.ticks, yt: yt?.ticks, x, y, xLabel, yLabel,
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
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.beginPath();
  for (const v of ct?.ticks ?? []) {
    const py = S(cy(v));
    ctx.moveTo(cb.x + cb.w, py); ctx.lineTo(cb.x + cb.w + 3, py);
    ctx.fillText(fmtTick(v, ct.step), cb.x + cb.w + 5, cy(v));
  }
  ctx.stroke();
  if (colorbarLabel) {
    ctx.save();
    ctx.fillStyle = STYLE.title;
    ctx.translate(w - 6, cb.y + cb.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText(colorbarLabel, 0, 0);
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
  drawAxes(ctx, dpr, plot, { xt: xt.ticks, yt: yt.ticks, x, y, xLabel, yLabel,
    xFmt: (v) => fmtTick(v, xt.step), yFmt: (v) => fmtTick(v, yt.step) });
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
  ctx.fillStyle = 'rgba(31,59,255,0.38)';
  ctx.fill();
  ctx.strokeStyle = '#8c9bff';
  ctx.lineWidth = 1;
  ctx.stroke();
  if (xlo < 0 && xhi > 0) {
    const S = snapper(dpr);
    ctx.strokeStyle = 'rgba(242,242,242,0.35)';
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(S(x(0)), plot.y); ctx.lineTo(S(x(0)), plot.y + plot.h);
    ctx.stroke();
    ctx.setLineDash([]);
  }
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
    ctx.fillStyle = '#07090f';
    ctx.fillRect(0, 0, 16, 16);
    ctx.fillStyle = '#1b1f2a';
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
    ctx.fillStyle = '#000';
    ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = d.color ?? STYLE.cursor;
    ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill();
  }
}
