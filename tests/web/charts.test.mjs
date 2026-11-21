// node --test tests/web/charts.test.mjs — tick computation, label formatting and the colour ramp.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { niceStep, niceTicks, ticksWithin, logTicks, fmtTick, fmtPow10, fmtNum, superscript, rampRGB, padDomain, seriesExtent } from '../../neuralmap/web/src/charts.js';

const isNice = (step) => {
  const m = step / 10 ** Math.floor(Math.log10(step) + 1e-9);
  return [1, 2, 5, 10].some((n) => Math.abs(m - n) < 1e-9);
};

test('niceStep rounds up to 1/2/5 x 10^k', () => {
  assert.equal(niceStep(0.27), 0.5);
  assert.equal(niceStep(97.5), 100);
  assert.equal(niceStep(1.3), 2);
  assert.equal(niceStep(3e-5), 5e-5);
  assert.equal(niceStep(0), 1);
});

test('niceTicks: 3-6 nice ticks that cover the data range', () => {
  const cases = [[0, 1], [0, 0.83], [10, 400], [3, 97], [-1.3, 2.7], [1e-5, 3e-5], [0, 12345], [-6.2, 6.2], [0.99, 1.01], [390, 391]];
  for (const [lo, hi] of cases) {
    const t = niceTicks(lo, hi);
    assert.ok(t.ticks.length >= 3 && t.ticks.length <= 6, `${lo}..${hi}: ${t.ticks}`);
    assert.ok(t.lo <= lo + 1e-12 && t.hi >= hi - 1e-12, `${lo}..${hi} covered by ${t.lo}..${t.hi}`);
    assert.ok(isNice(t.step), `step ${t.step}`);
    for (let i = 1; i < t.ticks.length; i++) assert.ok(Math.abs(t.ticks[i] - t.ticks[i - 1] - t.step) < t.step * 1e-6);
  }
  assert.deepEqual(niceTicks(0, 1).ticks, [0, 0.5, 1]);
  assert.deepEqual(niceTicks(10, 400).ticks, [0, 100, 200, 300, 400]);
});

test('niceTicks: degenerate and invalid ranges', () => {
  assert.equal(niceTicks(NaN, 1), null);
  assert.equal(niceTicks(0, Infinity), null);
  const z = niceTicks(0, 0);
  assert.ok(z.ticks.length >= 3 && z.lo < 0 && z.hi > 0);
  const c = niceTicks(5, 5);
  assert.ok(c.lo < 5 && c.hi > 5);
  assert.deepEqual(niceTicks(1, 0).ticks, niceTicks(0, 1).ticks);   // reversed input
});

test('ticksWithin keeps the domain fixed', () => {
  const t = ticksWithin(0, 1);
  assert.equal(t.lo, 0); assert.equal(t.hi, 1);
  assert.ok(t.ticks.every((v) => v >= 0 && v <= 1));
  const s = ticksWithin(10, 390);
  assert.ok(s.ticks.every((v) => v >= 10 && v <= 390) && s.ticks.length >= 3);
  // a symmetric domain just under a nice boundary still gets >= 3 interior ticks
  for (const [lo, hi] of [[-0.46, 0.46], [-6.25, 6.25], [0.01, 0.99], [3, 7]]) {
    const t = ticksWithin(lo, hi);
    assert.ok(t.ticks.length >= 3 && t.ticks.length <= 7, `${lo}..${hi}: ${t.ticks}`);
    assert.ok(t.ticks.every((v) => v >= lo && v <= hi));
  }
});

test('logTicks: whole decades, at most 5 ticks', () => {
  assert.deepEqual(logTicks(2e-4, 3e-3).exps, [-4, -3, -2]);
  const t = logTicks(1e-9, 1e3);
  assert.ok(t.ticks.length <= 5 && t.lo <= 1e-9 && t.hi >= 1e3);
  assert.deepEqual(logTicks(5, 5).exps, [0, 1]);
  assert.equal(logTicks(0, 1), null);
  assert.equal(logTicks(-1, 1), null);
});

test('tick and readout formatting', () => {
  assert.equal(fmtPow10(-4), '10⁻⁴');
  assert.equal(fmtPow10(0), '1');
  assert.equal(fmtPow10(1), '10');
  assert.equal(fmtPow10(12), '10¹²');
  assert.equal(superscript(-10), '⁻¹⁰');
  assert.equal(fmtTick(0.5, 0.5), '0.5');
  assert.equal(fmtTick(0.25, 0.05), '0.25');
  assert.equal(fmtTick(200, 100), '200');
  assert.equal(fmtTick(20000, 5000), '20k');
  assert.equal(fmtTick(2e-4, 1e-4), '2e-4');
  assert.equal(fmtTick(1e-17, 0.5), '0');                   // float noise at zero
  assert.equal(fmtNum(null), '—');
  assert.equal(fmtNum(NaN), '—');
  assert.equal(fmtNum(0.123456), '0.123');
  assert.equal(fmtNum(1.6e-3), '0.0016');
  assert.equal(fmtNum(2.5e-5), '2.50e-5');
  assert.equal(fmtNum(0), '0');
});

test('ramp (viridis) is luminance-monotone from dark purple to yellow', () => {
  const lum = ([r, g, b]) => 0.2126 * (r / 255) ** 2.2 + 0.7152 * (g / 255) ** 2.2 + 0.0722 * (b / 255) ** 2.2;
  let prev = -1;
  for (let i = 0; i <= 100; i++) {
    const L = lum(rampRGB(i / 100));
    assert.ok(L >= prev - 1e-9, `ramp luminance drops at ${i / 100}`);
    prev = L;
  }
  assert.deepEqual(rampRGB(0), [68, 1, 84]);
  assert.deepEqual(rampRGB(1), [253, 231, 37]);
  assert.deepEqual(rampRGB(-3), rampRGB(0));
  assert.deepEqual(rampRGB(NaN), rampRGB(0));
});

test('seriesExtent: on a log axis, exact zeros are data on the floor, not missing values', () => {
  const pts = (ys) => [{ points: ys.map((y, i) => ({ x: i * 10, y })) }];
  const allZero = seriesExtent(pts([0, 0, 0]), true);
  assert.equal(allZero.n, 0); assert.equal(allZero.floor, 3);              // dead layer: drawn, not "no data"
  const missing = seriesExtent(pts([null, NaN, null]), true);
  assert.equal(missing.n, 0); assert.equal(missing.floor, 0);              // genuinely nothing recorded
  const mixed = seriesExtent(pts([1e-3, 0, 1e-1, null]), true);
  assert.equal(mixed.n, 2); assert.equal(mixed.floor, 1);
  assert.equal(mixed.ylo, 1e-3); assert.equal(mixed.yhi, 1e-1);
  assert.equal(mixed.xlo, 0); assert.equal(mixed.xhi, 30);
  const lin = seriesExtent(pts([0, -1, 2]), false);                       // linear axis: zeros are ordinary
  assert.equal(lin.n, 3); assert.equal(lin.floor, 0); assert.equal(lin.ylo, -1);
});

test('padDomain widens a single-frame domain instead of producing an empty scale', () => {
  assert.deepEqual(padDomain(40, 40), [39, 41]);
  assert.deepEqual(padDomain(0, 100), [0, 100]);
  assert.deepEqual(padDomain(5, 1), [1, 5]);
  assert.equal(padDomain(NaN, 1), null);
});
