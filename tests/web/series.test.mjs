// node --test tests/web/series.test.mjs — series extraction, histogram-over-time matrix, roles, top-k, alerts.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { toPoints, valueAt, stepEdges, rebin, histMatrix, unitIndex, roleBadge, sampleKind, recentAlerts,
  hasStats, lossPoints, envelope } from '../../neuralmap/web/src/series.js';
import { Store } from '../../neuralmap/web/src/store.js';

test('toPoints breaks lines at missing / non-finite values and non-positive values on log axes', () => {
  const h = [{ step: 0, v: 1 }, { step: 10, v: null }, { step: 20, v: NaN }, { step: 30, v: 0 }, { step: 40, v: -2 }, { step: 50, v: 3 }];
  assert.deepEqual(toPoints(h).map((p) => p.y), [1, null, null, 0, -2, 3]);
  assert.deepEqual(toPoints(h, { positive: true }).map((p) => p.y), [1, null, null, null, null, 3]);
  assert.deepEqual(toPoints(h).map((p) => p.x), [0, 10, 20, 30, 40, 50]);
  const a = [{ step: 1, v: { entropy: [0.2, 0.9] } }, { step: 2, v: null }, { step: 3, v: { entropy: [0.1] } }];
  assert.deepEqual(toPoints(a, { pick: (v) => v.entropy?.[1] }).map((p) => p.y), [0.9, null, null]);
  assert.deepEqual(toPoints(undefined), []);
});

test('valueAt finds exact steps only', () => {
  const p = [{ x: 0, y: 1 }, { x: 10, y: 2 }, { x: 20, y: null }, { x: 30, y: 4 }];
  assert.equal(valueAt(p, 10), 2);
  assert.equal(valueAt(p, 30), 4);
  assert.equal(valueAt(p, 20), null);
  assert.equal(valueAt(p, 15), null);
  assert.equal(valueAt([], 0), null);
});

test('stepEdges centre columns on their steps', () => {
  assert.deepEqual(stepEdges([10, 20, 40]), [5, 15, 30, 50]);
  assert.deepEqual(stepEdges([7]), [6.5, 7.5]);
  assert.deepEqual(stepEdges([]), []);
});

test('rebin preserves mass', () => {
  const out = rebin([4, 8], [0, 1, 2], [0, 0.5, 1.5, 2]);
  assert.deepEqual(out, [2, 2 + 4, 4]);
  assert.equal(rebin([1, 2, 3], [0, 1, 2, 3], [-1, 4]).reduce((a, b) => a + b), 6);
});

// O(src x dst) reference: the sweep must give the same answer on arbitrary (re-ranged) edges
function rebinRef(counts, src, dst) {
  const out = new Array(dst.length - 1).fill(0);
  counts.forEach((c, i) => {
    const a = src[i], b = src[i + 1];
    if (!Number.isFinite(c) || !(b > a)) return;
    for (let j = 0; j < out.length; j++) {
      const lo = Math.max(a, dst[j]), hi = Math.min(b, dst[j + 1]);
      if (hi > lo) out[j] += (c * (hi - lo)) / (b - a);
    }
  });
  return out;
}
test('rebin sweep matches the brute-force overlap on random non-uniform edges', () => {
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const edges = (n, lo, hi) => {
    const e = [lo];
    for (let i = 0; i < n; i++) e.push(e[e.length - 1] + rnd() * (hi - lo) / n * 2);
    return e;
  };
  for (let t = 0; t < 200; t++) {
    const src = edges(32, -5 + rnd() * 4, 5), dst = edges(1 + Math.floor(rnd() * 40), -8 + rnd() * 6, 8);
    const counts = Array.from({ length: 32 }, () => (rnd() < 0.2 ? 0 : Math.floor(rnd() * 1000)));
    const got = rebin(counts, src, dst), want = rebinRef(counts, src, dst);
    assert.equal(got.length, want.length);
    got.forEach((v, i) => assert.ok(Math.abs(v - want[i]) < 1e-9 * Math.max(1, want[i]), `case ${t} bin ${i}: ${v} vs ${want[i]}`));
  }
});

test('histMatrix re-bins frames whose edges were re-ranged by the recorder (mass kept per column)', () => {
  const e1 = Array.from({ length: 33 }, (_, i) => -1 + i / 16);   // [-1, 1]
  const e2 = Array.from({ length: 33 }, (_, i) => -4 + i / 4);    // re-ranged to [-4, 4]
  const c = Array.from({ length: 32 }, (_, i) => i + 1);
  const counts = [{ step: 0, v: c }, { step: 10, v: c }], edges = [{ step: 0, v: e1 }, { step: 10, v: e2 }];
  const m = histMatrix(counts, edges, { rows: 32 });
  assert.equal(m.yEdges[0], -4); assert.equal(m.yEdges[32], 4);
  const total = c.reduce((a, b) => a + b, 0);
  for (let col = 0; col < 2; col++) {
    const mass = m.matrix.reduce((a, row) => a + (10 ** row[col] - 1), 0);
    assert.ok(Math.abs(mass - total) < 1e-6, `column ${col}: ${mass}`);
  }
});

const E = [-1, 0, 1, 2];
test('histMatrix: rows = bins (bottom first), columns = steps, log10(1 + count), null where missing', () => {
  const counts = [{ step: 0, v: [9, 0, 99] }, { step: 10, v: null }, { step: 20, v: [0, 999, 0] }];
  const edges = [{ step: 0, v: E }, { step: 10, v: null }, { step: 20, v: E }];
  const m = histMatrix(counts, edges);
  assert.equal(m.cols, 3);
  assert.equal(m.matrix.length, 3);
  assert.deepEqual(m.yEdges, E);
  assert.deepEqual(m.xEdges, [-5, 5, 15, 25]);
  assert.equal(m.matrix[0][0], 1);                    // log10(1 + 9)
  assert.equal(m.matrix[2][0], 2);                    // log10(1 + 99), top bin
  assert.equal(m.matrix[1][1], null);                 // frame without a histogram
  assert.equal(m.matrix[1][2], 3);
  assert.equal(m.vmax, 3);
});

test('histMatrix merges columns beyond maxCols (mean count) and re-bins differing edges', () => {
  const n = 10;
  const counts = Array.from({ length: n }, (_, i) => ({ step: i * 10, v: [i, 0] }));
  const edges = counts.map((c) => ({ step: c.step, v: [0, 1, 2] }));
  const m = histMatrix(counts, edges, { maxCols: 4 });
  assert.equal(m.cols, 4);                            // groups of 3 frames: 0-2, 3-5, 6-8, 9
  assert.ok(Math.abs(m.matrix[0][0] - Math.log10(1 + 1)) < 1e-12);       // mean(0,1,2) = 1
  assert.ok(Math.abs(m.matrix[0][3] - Math.log10(1 + 9)) < 1e-12);
  assert.equal(m.xEdges[0], -5);
  assert.equal(m.xEdges[4], 95);
  // edges differ between frames: common grid spanning both, mass preserved per column
  const c2 = [{ step: 0, v: [10, 10] }, { step: 1, v: [20, 20] }];
  const e2 = [{ step: 0, v: [0, 1, 2] }, { step: 1, v: [0, 2, 4] }];
  const r = histMatrix(c2, e2, { rows: 8 });
  assert.equal(r.yEdges[0], 0);
  assert.equal(r.yEdges[8], 4);
  assert.equal(r.matrix.length, 8);
  const mass = (c) => r.matrix.reduce((a, row) => a + (10 ** row[c] - 1), 0);
  assert.ok(Math.abs(mass(0) - 20) < 1e-9 && Math.abs(mass(1) - 40) < 1e-9);
  assert.equal(histMatrix([], []), null);
  assert.equal(histMatrix([{ step: 0, v: null }], [{ step: 0, v: null }]), null);
});

test('histMatrix works on live Store history views', () => {
  const s = new Store();
  const f = (step) => ({ step, layers: { a: { act_hist: [1, 2, 3], hist_edges: [0, 1, 2, 3] } } });
  s.setFrames([f(0), f(10)]);
  const h = s.history('a', 'act_hist'), e = s.history('a', 'hist_edges');
  assert.equal(histMatrix(h, e).cols, 2);
  s.addFrame(f(20));
  assert.equal(histMatrix(h, e).cols, 3);             // same views, grown in place
});

test('unitIndex maps unit ids to sampled positions', () => {
  const node = { sampled_units: [0, 2, 4, 6] };
  assert.equal(unitIndex(node, 4), 2);
  assert.equal(unitIndex(node, 3), -1);
  assert.equal(unitIndex(node, null), -1);
  assert.equal(unitIndex({ sampled_units: [] }, 5), 5);
  assert.equal(unitIndex(null, 1), -1);
});

test('roleBadge: measured facts vs hypotheses (bool from analysis.py, string from hand-written roles)', () => {
  assert.deepEqual(roleBadge({ role: 'dead layer', hypothesis: false, evidence: 'x' }), { badge: 'MEASURED', note: null });
  assert.deepEqual(roleBadge({ role: 'attention: mixed head', hypothesis: true }), { badge: 'HYPOTHESIS', note: null });
  assert.deepEqual(roleBadge({ role: 'r', hypothesis: 'units act as detectors' }), { badge: 'MEASURED', note: 'units act as detectors' });
  assert.deepEqual(roleBadge({ role: 'r' }), { badge: null, note: null });   // no claim: no badge
  assert.equal(roleBadge(undefined), null);
});

test('sampleKind recognises the recorder formats', () => {
  assert.equal(sampleKind('hello'), 'text');
  assert.equal(sampleKind([1, 2, 3]), 'tokens');
  assert.equal(sampleKind({ image: 'AAAA' }), 'image');
  assert.equal(sampleKind({ foo: 1 }), 'unknown');
  assert.equal(sampleKind(null), 'unknown');
  assert.equal(sampleKind([1.5]), 'unknown');
});

test('recentAlerts: newest first, up to the cursor, per layer, capped', () => {
  const frames = [
    { step: 0, alerts: [{ step: 0, layer: 'a', kind: 'dead' }] },
    { step: 10, alerts: [] },
    { step: 20, alerts: [{ step: 20, layer: 'b', kind: 'stalled' }, { step: 20, layer: null, kind: 'loss_spike' }] },
    { step: 30, alerts: [{ step: 30, layer: 'a', kind: 'saturated' }] },
  ];
  assert.deepEqual(recentAlerts(frames, 3, 6).map((a) => a.kind), ['saturated', 'loss_spike', 'stalled', 'dead']);
  assert.deepEqual(recentAlerts(frames, 2, 6).map((a) => a.kind), ['loss_spike', 'stalled', 'dead']);
  assert.deepEqual(recentAlerts(frames, 3, 2).map((a) => a.kind), ['saturated', 'loss_spike']);
  assert.deepEqual(recentAlerts(frames, 3, 6, 'a').map((a) => a.step), [30, 0]);
  assert.deepEqual(recentAlerts(frames, -1, 6), []);
});

test('hasStats, lossPoints and envelope', () => {
  const frames = [{ step: 0, loss: 2, layers: { a: {} } }, { step: 1, loss: null, layers: {} }, { step: 2, loss: NaN, layers: {} }];
  assert.equal(hasStats(frames, 'a'), true);
  assert.equal(hasStats(frames, 'pool1'), false);
  assert.deepEqual(lossPoints(frames).map((p) => p.y), [2, null, null]);
  const pts = Array.from({ length: 100 }, (_, i) => ({ x: i, y: i % 2 ? 1 : 3 }));
  const env = envelope(pts, 10);
  assert.equal(env.length, 10);
  assert.deepEqual([env[0].lo, env[0].hi], [1, 3]);
  assert.deepEqual(envelope([{ x: 0, y: null }], 10), []);
});
