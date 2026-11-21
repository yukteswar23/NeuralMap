// node --test tests/web/  — Store events, history views and memory caps.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Store, FULL_PAYLOAD_FRAMES, UNIT_ACT_FRAMES } from '../../neuralmap/web/src/store.js';

const edges = Array.from({ length: 33 }, (_, i) => -4 + i * 0.25);
const frame = (step) => ({
  step, t: step, loss: 1 / (step + 1), alerts: [],
  layers: {
    a: {
      act_mean: step, act_std: 1, dead_frac: 0.1, sat_frac: 0, grad_norm: step * 2,
      act_hist: new Array(32).fill(1), hist_edges: [...edges], unit_act: [step, step + 1, step + 2],
      feature_maps: ['AAAA'], attn: { patterns: ['BBBB'], entropy: [0.5] },
    },
  },
});
const record = (s) => {
  const ev = [];
  for (const t of ['graph', 'frame', 'frames', 'cursor', 'select', 'roles']) s.addEventListener(t, (e) => ev.push([t, e.detail]));
  return ev;
};

test('bulk setFrames emits one frames event and one cursor event', () => {
  const s = new Store();
  s.setMeta({}, false);
  const ev = record(s);
  s.setFrames(Array.from({ length: 50 }, (_, i) => frame(i * 10)));
  assert.deepEqual(ev.map(([t]) => t), ['frames', 'cursor']);
  assert.equal(ev[0][1].added, 50);
  assert.equal(s.frames.length, 50);
});

test('addFrame emits frame {frame, live} for live appends', () => {
  const s = new Store();
  s.setMeta({}, true);
  const ev = record(s);
  const f = frame(10);
  s.addFrame(f);
  const fe = ev.find(([t]) => t === 'frame');
  assert.equal(fe[1].frame, f);
  assert.equal(fe[1].live, true);
  assert.equal(s.cursor, 0);
});

test('history() is a stable view that grows in place', () => {
  const s = new Store();
  s.setMeta({}, true);
  s.setFrames([frame(0), frame(10)]);
  const h = s.history('a', 'grad_norm');
  assert.equal(s.history('a', 'grad_norm'), h, 'same array instance on repeated calls');
  s.addFrame(frame(20));
  assert.equal(h.length, 3);
  assert.deepEqual(h[2], { step: 20, v: 40 });
  assert.equal(s.history('b', 'grad_norm')[0].v, null);
});

test('replacing the frame under the cursor re-emits cursor; out-of-order insert keeps order', () => {
  const s = new Store();
  s.setMeta({}, false);
  s.setFrames([frame(0), frame(10), frame(20)]);
  s.setCursor(1);
  const ev = record(s);
  const g = frame(10);
  g.loss = 99;
  s.addFrame(g);
  const cur = ev.filter(([t]) => t === 'cursor');
  assert.equal(cur.length, 1);
  assert.equal(cur[0][1].frame.loss, 99);
  s.addFrame(frame(5));
  assert.deepEqual(s.frames.map((f) => f.step), [0, 5, 10, 20]);
  assert.equal(s.current().step, 10, 'cursor still points at the same frame');
  assert.equal(s.history('a', 'act_mean').length, 4);
});

test('heavy payloads are trimmed beyond the caps; scalars and histograms are kept', () => {
  const s = new Store();
  s.setMeta({}, true);
  const n = UNIT_ACT_FRAMES + 5;
  s.setFrames(Array.from({ length: n }, (_, i) => frame(i)));
  const first = s.frames[0].layers.a;
  const lastFull = s.frames[n - FULL_PAYLOAD_FRAMES].layers.a;
  const trimmed = s.frames[n - FULL_PAYLOAD_FRAMES - 1].layers.a;
  assert.equal(first.feature_maps, null);
  assert.equal(first.attn.patterns, null);
  assert.deepEqual(first.attn.entropy, [0.5]);
  assert.equal(first.unit_act, null);
  assert.equal(first.act_hist.length, 32);
  assert.equal(first.act_mean, 0);
  assert.deepEqual(lastFull.feature_maps, ['AAAA']);
  assert.equal(trimmed.feature_maps, null);
  assert.ok(s.frames[n - 1].layers.a.unit_act instanceof Float32Array);
  assert.ok(s.frames[n - UNIT_ACT_FRAMES].layers.a.unit_act instanceof Float32Array);
  assert.equal(s.frames[n - UNIT_ACT_FRAMES - 1].layers.a.unit_act, null);
  assert.ok(s.frames[0].trimmed.payload && s.frames[0].trimmed.units);
  assert.equal(s.frames[1].layers.a.hist_edges, s.frames[0].layers.a.hist_edges, 'identical edges are shared');
  assert.equal(s.unitHistory('a', 1).length, UNIT_ACT_FRAMES);
});

test('alerts window and selection', () => {
  const s = new Store();
  s.setMeta({}, false);
  const fs = Array.from({ length: 10 }, (_, i) => frame(i));
  fs[2].alerts = [{ step: 2, kind: 'dead' }];
  fs[8].alerts = [{ step: 8, kind: 'stalled' }];
  s.setFrames(fs);
  s.setCursor(9);
  assert.equal(s.alerts().length, 2);
  assert.deepEqual(s.alerts({ window: 5 }).map((a) => a.step), [8]);
  s.select('a', 2);
  assert.deepEqual(s.selection, { layer: 'a', unit: 2 });
  s.select(null, 3);
  assert.deepEqual(s.selection, { layer: null, unit: null });
});

test('canonical neuron and cluster selection are shared UI state', () => {
  const s = new Store(), seen = [];
  s.addEventListener('select-neuron', (e) => seen.push(e.detail));
  s.selectNeuron('blocks.0.attn:17');
  assert.deepEqual(s.selection, { layer: 'blocks.0.attn', unit: 17 });
  assert.equal(s.neuronSelection, 'blocks.0.attn:17');
  assert.deepEqual(seen.at(-1), { id: 'blocks.0.attn:17', layer: 'blocks.0.attn', index: 17 });
  s.selectNeuron(null);
  assert.equal(s.neuronSelection, null);
  const clusters = [];
  s.addEventListener('hover-cluster', (e) => clusters.push(e.detail.cluster));
  s.hoverCluster(3); s.hoverCluster(3); s.hoverCluster(-1);
  assert.deepEqual(clusters, [3, null]);
});

test('a held history view stays live across a replace and an out-of-order insert', () => {
  const s = new Store();
  s.setMeta({}, true);
  s.setFrames([frame(0), frame(10), frame(30)]);
  const h = s.history('a', 'grad_norm');
  const g = frame(10);
  g.layers.a.grad_norm = 99;
  s.addFrame(g);                       // replace
  s.addFrame(frame(20));               // out of order
  s.setFrames([frame(5), frame(40)]);  // bulk with one out-of-order and one append
  assert.equal(s.history('a', 'grad_norm'), h, 'same array instance');
  assert.deepEqual(h.map((e) => e.step), [0, 5, 10, 20, 30, 40]);
  assert.deepEqual(h.map((e) => e.v), [0, 10, 99, 40, 60, 80]);
  assert.deepEqual(h.map((e) => e.step), s.frames.map((f) => f.step));
});

test('cursor events carry their source so only single time steps animate', () => {
  const s = new Store();
  s.setMeta({}, true);
  const ev = record(s);
  s.setFrames([frame(0), frame(10)]);
  s.addFrame(frame(20));
  s.setCursor(1);
  s.setFollow(true);
  const cur = ev.filter(([t]) => t === 'cursor').map(([, d]) => [d.source, d.prev, d.cursor]);
  assert.deepEqual(cur, [['bulk', -1, 1], ['live', 1, 2], ['user', 2, 1], ['follow', 1, 2]]);
});

// ---- run-wide normalisers ------------------------------------------------------------------------

const nf = (step, ua, g) => ({ step, alerts: [], layers: { a: { unit_act: ua, grad_norm: g }, b: { unit_act: null, grad_norm: null } } });

test('runStats: per-layer unit max, mean |act| max and log10 grad range over all loaded frames', () => {
  const s = new Store();
  s.setMeta({}, false);
  s.setFrames([nf(0, [1, 2, null], 0.01), nf(10, [4, 0, 0], 100), nf(20, [0.5, 0.5, 0.5], 1)]);
  const R = s.runStats;
  assert.equal(R.unitMax.get('a'), 4);
  assert.equal(R.unitMax.has('b'), false);
  assert.ok(Math.abs(R.meanAbsMax.get('a') - 1.5) < 1e-6);     // mean of [1, 2] (NaN unit excluded)
  assert.ok(Math.abs(R.meanAbsMaxAll - 1.5) < 1e-6);
  assert.equal(R.gradLogLo, -2);
  assert.equal(R.gradLogHi, 2);
});

test('runStats ignore non-finite / zero values and do not shrink when old unit_act is trimmed', () => {
  const s = new Store();
  s.setMeta({}, true);
  s.addFrame(nf(0, [9, NaN], 0));                        // big early unit, zero grad (no log)
  for (let i = 1; i <= UNIT_ACT_FRAMES + 5; i++) s.addFrame(nf(i, [1, 1], Infinity));
  assert.equal(s.frames[0].layers.a.unit_act, null);     // trimmed...
  assert.equal(s.runStats.unitMax.get('a'), 9);          // ...but the normaliser still remembers it
  assert.equal(s.runStats.gradLogLo, Infinity);          // no finite positive grad seen
});

test('a replay frame normalises identically however the cursor got there', () => {
  const s = new Store();
  s.setMeta({}, false);
  s.setFrames(Array.from({ length: 30 }, (_, i) => nf(i, [i, 2 * i], 10 ** (i / 10))));
  const snap = () => ({ u: s.runStats.unitMax.get('a'), g: [s.runStats.gradLogLo, s.runStats.gradLogHi] });
  s.setCursor(5); const a = snap();
  s.setCursor(29); s.setCursor(0); s.setCursor(5);
  assert.deepEqual(snap(), a);
});

test("follow changes emit 'follow' (HUD MODE must not go stale when space pauses a live run)", () => {
  const s = new Store();
  s.setMeta({}, true);
  s.setFrames([frame(0), frame(10), frame(20)]);
  const ev = [];
  s.addEventListener('follow', (e) => ev.push(e.detail.follow));
  s.setFollow(false);                  // space while following: no cursor move, but MODE must change
  s.setFollow(false);                  // unchanged: no event
  s.setFollow(true);
  s.setCursor(0);                      // scrubbing back leaves follow
  s.setCursor(1);                      // still not following: no event
  s.setCursor(2);                      // landing on the newest frame re-enables it
  assert.deepEqual(ev, [false, true, false, true]);
});
