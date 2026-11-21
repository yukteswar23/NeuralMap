// node --test tests/web/census.test.mjs — census client: binary decode, source paths, interpolation flags,
// semantic-zoom thresholds, metric colour mapping, picking id codec.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  ARRAYS, CORE, FLAG, decodeF16, decodeArray, interpolate, bracket, censusSource, CensusStore,
  ZOOM, zoomLevel, METRICS, metricColors, statusOf, STATUS, encodeId, decodeId,
} from '../../neuralmap/web/src/census.js';
import { THEMES, viridis } from '../../neuralmap/web/src/theme.js';

const u16 = (...v) => new Uint16Array(v).buffer;

test('decodeF16 is exact for known bit patterns', () => {
  const bits = [0x0000, 0x8000, 0x3C00, 0xBC00, 0x4000, 0x3555, 0x7BFF, 0x0001, 0x03FF, 0x0400, 0x7C00, 0xFC00, 0x3800, 0xC500];
  const want = [0, -0, 1, -1, 2, 0.333251953125, 65504, 2 ** -24, 1023 * 2 ** -24, 2 ** -14, Infinity, -Infinity, 0.5, -5];
  const got = decodeF16(u16(...bits));
  assert.ok(got instanceof Float32Array);
  assert.equal(got.length, bits.length);
  want.forEach((w, i) => assert.ok(Object.is(got[i], Math.fround(w)), `0x${bits[i].toString(16)}: ${got[i]} != ${w}`));
  const nan = decodeF16(u16(0x7E00, 0x7C01, 0xFE00));
  assert.ok([...nan].every(Number.isNaN));
  // accepts a Uint16Array view at a byte offset as well as an ArrayBuffer
  const buf = new ArrayBuffer(6);
  new Uint16Array(buf).set([0, 0x3C00, 0x4000]);
  assert.deepEqual([...decodeF16(new Uint16Array(buf, 2, 2))], [1, 2]);
});

test('ARRAYS mirrors the Python schema and decodeArray types each array', () => {
  assert.deepEqual(ARRAYS.pos, ['f16', 3]);
  assert.deepEqual(ARRAYS.metrics, ['f16', 4]);
  assert.deepEqual(ARRAYS.flags, ['u8', 1]);
  assert.deepEqual(ARRAYS.layer, ['u16', 1]);
  assert.deepEqual(ARRAYS.index, ['u32', 1]);
  assert.deepEqual(ARRAYS.box, ['u16', 12]);
  assert.deepEqual(ARRAYS.e8, ['f16', 8]);
  assert.deepEqual(CORE, ['pos', 'pos_raw', 'metrics', 'flags', 'layer', 'cluster', 'index']);
  assert.deepEqual(FLAG, { SILENT: 1, CONSTANT: 2, GRAD_STALE: 4, NO_SUPPORT: 8 });
  assert.ok(decodeArray('pos', u16(0x3C00, 0, 0)) instanceof Float32Array);
  assert.ok(decodeArray('flags', new Uint8Array([1, 2]).buffer) instanceof Uint8Array);
  assert.ok(decodeArray('layer', u16(3)) instanceof Uint16Array);
  assert.deepEqual([...decodeArray('index', new Uint32Array([7, 70000]).buffer)], [7, 70000]);
  assert.throws(() => decodeArray('nope', new ArrayBuffer(2)), /unknown census array/);
});

test('interpolate is a lerp into out (no allocation) with exact endpoints', () => {
  const a = new Float32Array([0, 1, -2]), b = new Float32Array([2, 1, 2]), out = new Float32Array(3);
  assert.equal(interpolate(a, b, 0.25, out), out);
  assert.deepEqual([...out], [0.5, 1, -1]);
  interpolate(a, b, 0, out); assert.deepEqual([...out], [...a]);
  interpolate(a, b, 1, out); assert.deepEqual([...out], [...b]);
});

test('bracket flags measured only at census steps', () => {
  const steps = [80, 160, 240];
  assert.deepEqual(bracket(steps, 160), { from: 1, to: 1, t: 0, measured: 1 });
  assert.deepEqual(bracket(steps, 80), { from: 0, to: 0, t: 0, measured: 0 });
  assert.deepEqual(bracket(steps, 240), { from: 2, to: 2, t: 0, measured: 2 });
  assert.deepEqual(bracket(steps, 120), { from: 0, to: 1, t: 0.5, measured: null });
  assert.deepEqual(bracket(steps, 180), { from: 1, to: 2, t: 0.25, measured: null });
  assert.deepEqual(bracket(steps, 10), { from: 0, to: 0, t: 0, measured: null });     // before the first: held
  assert.deepEqual(bracket(steps, 999), { from: 2, to: 2, t: 0, measured: null });    // after the last: held
  assert.equal(bracket([], 5), null);
});

/** In-memory census run served through a fake fetch (API or static paths). */
function fakeRun({ n = 4, steps = [100, 200], api = true } = {}) {
  const files = new Map();
  const censuses = steps.map((step, k) => ({ step, k, n, path: `census/${k}`, arrays: CORE }));
  const index = { format: 1, provenance: {}, censuses };
  const layers = [{ id: 'fc1', n: 2, offset: 0, kind: 'linear' }, { id: 'fc2', n: n - 2, offset: 2, kind: 'linear' }];
  const f16 = { 0: 0x0000, 1: 0x3C00, 2: 0x4000, 4: 0x4400 };
  const pre = api ? '/api/census' : 'runs/r/census';
  files.set(api ? '/api/census' : `${pre}/index.json`, JSON.stringify(index));
  steps.forEach((step, k) => {
    files.set(api ? `${pre}/${k}/meta` : `${pre}/${k}/meta.json`, JSON.stringify({ step, n, k, layers, clusters: [], arrays: CORE }));
    const v = k === 0 ? 0 : 4;                                          // census 0 at origin, census 1 at (4,4,4)
    const arr = {
      pos: new Uint16Array(n * 3).fill(f16[v]), pos_raw: new Uint16Array(n * 3).fill(f16[k === 0 ? 1 : 2]),
      metrics: new Uint16Array(n * 4).fill(f16[1]), flags: new Uint8Array(n), layer: new Uint16Array([0, 0, 1, 1]),
      cluster: new Uint16Array(n), index: new Uint32Array([0, 1, 0, 1]),
    };
    for (const [name, a] of Object.entries(arr)) files.set(api ? `${pre}/${k}/${name}` : `${pre}/${k}/${name}.bin`, a.buffer);
  });
  const requests = [];
  const fetchFn = async (url) => {
    requests.push(url);
    const path = url.split('?')[0];
    const body = files.get(path);
    if (body === undefined) return { ok: false, status: 404 };
    return { ok: true, status: 200, json: async () => JSON.parse(body), arrayBuffer: async () => body };
  };
  return { fetchFn, requests, index };
}

test('censusSource: API paths (with token) and static run-directory paths', async () => {
  const api = fakeRun({ api: true });
  const s = censusSource({ token: 'abc', fetchFn: api.fetchFn });
  assert.equal((await s.index()).censuses.length, 2);
  assert.equal((await s.meta(1)).step, 200);
  assert.ok((await s.array(0, 'pos')) instanceof ArrayBuffer);
  assert.deepEqual(api.requests, ['/api/census?token=abc', '/api/census/1/meta?token=abc', '/api/census/0/pos?token=abc']);

  const st = fakeRun({ api: false });
  const s2 = censusSource({ runPath: 'runs/r/', token: 'ignored', fetchFn: st.fetchFn });
  await s2.index(); await s2.meta(0); await s2.array(1, 'flags');
  assert.deepEqual(st.requests, ['runs/r/census/index.json', 'runs/r/census/0/meta.json', 'runs/r/census/1/flags.bin']);

  const none = censusSource({ fetchFn: async () => ({ ok: false, status: 404 }) });
  assert.equal(await none.index(), null);                 // no census in this run: null, not an error
});

test('CensusStore loads frames and frameAt interpolates aligned positions only between censuses', async () => {
  const { fetchFn } = fakeRun({ steps: [100, 200] });
  const store = new CensusStore(censusSource({ fetchFn }));
  const events = [];
  store.addEventListener('index', () => events.push('index'));
  store.addEventListener('load', (e) => events.push(`load:${e.detail.k}`));
  const idx = await store.loadIndex();
  assert.deepEqual(store.steps, [100, 200]);
  assert.equal(idx.length, 2);
  const f0 = await store.load(0);
  assert.equal(f0.n, 4); assert.equal(f0.step, 100);
  assert.ok(f0.pos instanceof Float32Array && f0.pos.length === 12);
  assert.ok(f0.layer instanceof Uint16Array && f0.index instanceof Uint32Array);
  assert.equal(await store.load(0), f0);                          // cached
  await store.load(1);
  assert.deepEqual(events, ['index', 'load:0', 'load:1']);

  let fr = store.frameAt(150);
  assert.equal(fr.measured, null); assert.ok(fr.interpolated);
  assert.equal(fr.from, 0); assert.equal(fr.to, 1); assert.equal(fr.t, 0.5); assert.equal(fr.nearest, 1);
  assert.equal(fr.pos[0], 2);
  fr = store.frameAt(200);
  assert.equal(fr.measured, 1); assert.ok(!fr.interpolated); assert.equal(fr.pos[5], 4);
  fr = store.frameAt(120);
  assert.equal(fr.nearest, 0); assert.ok(Math.abs(fr.pos[0] - 0.8) < 1e-6);
  // raw coordinates are never interpolated (each census has its own frame): nearest measured census
  fr = store.frameAt(150, 'raw');
  assert.equal(fr.interpolated, false); assert.equal(fr.from, fr.to); assert.equal(fr.measured, null);
  assert.equal(fr.pos[0], fr.from === 0 ? 1 : 2);
  fr = store.frameAt(100, 'raw');
  assert.equal(fr.measured, 0); assert.equal(fr.pos[0], 1);
  // the frame used for values (tooltips, colours) is always a measured census
  assert.equal(store.frameAt(150).frame.k, 1);
  assert.equal(store.frameAt(110).frame.k, 0);
});

test('frameAt falls back to the nearest loaded census while a neighbour is still loading', async () => {
  const run = fakeRun({ steps: [100, 200] });
  let release;
  const gate = new Promise((r) => { release = r; });
  const fetchFn = async (url) => { if (url.includes('/census/0/')) await gate; return run.fetchFn(url); };
  const store = new CensusStore(censusSource({ fetchFn }));
  await store.loadIndex();
  assert.equal(store.frameAt(150), null);                       // nothing loaded yet (both now requested)
  await store.load(1);
  const fr = store.frameAt(150);
  assert.equal(fr.from, 1); assert.equal(fr.to, 1); assert.equal(fr.interpolated, false);
  assert.equal(fr.pending, true); assert.equal(fr.frame.k, 1);
  const loaded = new Promise((r) => store.addEventListener('load', r, { once: true }));
  release();
  await loaded;                                                 // the missing neighbour arrives
  assert.equal(store.frameAt(150).interpolated, true);
});

test('frameAt keeps positions and measured values on one census when neuron counts change', async () => {
  const source = {
    index: async () => ({ censuses: [{ k: 0, step: 100 }, { k: 1, step: 200 }] }),
    meta: async (k) => ({ step: 100 + 100 * k, n: k ? 5 : 4, layers: [] }),
    array: async (k, name) => {
    const n = k ? 5 : 4;
    if (name === 'pos' || name === 'pos_raw') return new Uint16Array(3 * n).fill(k ? 0x4000 : 0x3c00).buffer;
    if (name === 'metrics') return new Uint16Array(4 * n).buffer;
    if (name === 'flags') return new Uint8Array(n).buffer;
    if (name === 'layer' || name === 'cluster') return new Uint16Array(n).buffer;
    return new Uint32Array(n).buffer;
    },
  };
  const store = new CensusStore(source);
  await store.loadIndex();
  await Promise.all([store.load(0), store.load(1)]);

  const early = store.frameAt(120);
  assert.equal(early.nearest, 0); assert.equal(early.frame.n, 4); assert.equal(early.pos.length, 12);
  assert.equal(early.interpolated, false); assert.equal(early.from, 0); assert.equal(early.to, 0);
  const late = store.frameAt(180);
  assert.equal(late.nearest, 1); assert.equal(late.frame.n, 5); assert.equal(late.pos.length, 15);
  assert.equal(late.interpolated, false); assert.equal(late.from, 1); assert.equal(late.to, 1);
});

test('semantic zoom thresholds (ratio = camera distance / fit distance) with hysteresis', () => {
  assert.ok(ZOOM.near < 1 && ZOOM.far > 1);
  assert.equal(zoomLevel(1), 'mid');
  assert.equal(zoomLevel(ZOOM.far + 0.01), 'far');
  assert.equal(zoomLevel(ZOOM.far - 0.01), 'mid');
  assert.equal(zoomLevel(ZOOM.near - 0.01), 'near');
  assert.equal(zoomLevel(ZOOM.near + 0.01), 'mid');
  // hysteresis: a level is kept until the ratio leaves it by the band
  assert.equal(zoomLevel(ZOOM.far - 0.01, 'far'), 'far');
  assert.equal(zoomLevel(ZOOM.far * (1 - ZOOM.band) - 0.01, 'far'), 'mid');
  assert.equal(zoomLevel(ZOOM.near + 0.01, 'near'), 'near');
  assert.equal(zoomLevel(ZOOM.near * (1 + ZOOM.band) + 0.01, 'near'), 'mid');
});

const hexRGB = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const rgbAt = (rgb, i) => [rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]];

function frameOf({ n = 10 } = {}) {
  const metrics = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    metrics[4 * i] = i;                                         // mean_abs 0..9
    metrics[4 * i + 1] = i === 0 ? 0 : i === 1 ? NaN : 10 ** (i - 6);   // grad: 0, null, 1e-4 .. 1e3
    metrics[4 * i + 2] = i === 3 ? 0.9 : NaN;                   // sat
  }
  const flags = new Uint8Array(n);
  flags[1] = FLAG.SILENT | FLAG.CONSTANT; flags[2] = FLAG.CONSTANT;
  const layer = Uint16Array.from({ length: n }, (_, i) => i);   // 10 layers: colours cycle after 7
  const cluster = Uint16Array.from({ length: n }, (_, i) => i % 3);
  return { n, metrics, flags, layer, cluster, meta: { layers: Array.from({ length: n }, (_, i) => ({ id: `L${i}` })), clusters: [] } };
}

test('metric colour mapping: categorical layers / clusters with shape cue, viridis for continuous', () => {
  assert.deepEqual(METRICS, ['layer', 'cluster', 'mean_abs', 'grad', 'status']);
  const f = frameOf();
  for (const theme of [THEMES.light, THEMES.dark]) {
    const L = metricColors(f, 'layer', theme);
    assert.equal(L.rgb.length, 30); assert.equal(L.shape.length, 10);
    for (let i = 0; i < 10; i++) {
      assert.deepEqual(rgbAt(L.rgb, i), hexRGB(theme.categorical[i % 7]));
      assert.equal(L.shape[i], Math.floor(i / 7));            // colours cycle -> marker-shape cue
    }
    assert.equal(L.legend.kind, 'categorical'); assert.equal(L.legend.items[8].label, 'L8');
    const C = metricColors(f, 'cluster', theme);
    assert.deepEqual(rgbAt(C.rgb, 4), hexRGB(theme.categorical[1]));
  }
  const t = THEMES.light;
  const M = metricColors(f, 'mean_abs', t);
  assert.equal(M.legend.kind, 'continuous'); assert.equal(M.legend.log, false);
  assert.equal(M.legend.lo, 0);
  assert.deepEqual(rgbAt(M.rgb, 0), viridis(0));
  assert.deepEqual(rgbAt(M.rgb, 9), viridis(1));
  assert.ok(M.shape.every((s) => s === 0));
  const G = metricColors(f, 'grad', t);
  assert.equal(G.legend.log, true);
  assert.deepEqual(rgbAt(G.rgb, 0), hexRGB(t.dead));            // 0 and null -> neutral, not the ramp
  assert.deepEqual(rgbAt(G.rgb, 1), hexRGB(t.dead));
  assert.deepEqual(rgbAt(G.rgb, 2), viridis(0));               // 1e-4 = log lo
  assert.deepEqual(rgbAt(G.rgb, 9), viridis(1));               // 1e3  = log hi
  const mid = rgbAt(G.rgb, 5);                                  // 1e-1: 3/7 of the log range
  assert.deepEqual(mid, viridis(3 / 7));
  const S = metricColors(f, 'status', t);
  assert.equal(statusOf(f.flags[1], NaN), STATUS.SILENT);
  assert.equal(statusOf(f.flags[2], NaN), STATUS.CONSTANT);
  assert.equal(statusOf(0, 0.9), STATUS.SATURATED);
  assert.equal(statusOf(0, NaN), STATUS.ACTIVE);
  assert.equal(S.shape[1], STATUS.SILENT); assert.equal(S.shape[3], STATUS.SATURATED); assert.equal(S.shape[5], STATUS.ACTIVE);
  assert.notDeepEqual(rgbAt(S.rgb, 1), rgbAt(S.rgb, 5));
  assert.ok(S.legend.items.some((x) => x.label === 'silent on probe'));
  assert.ok(!S.legend.items.some((x) => /dead/i.test(x.label)));
  // out buffers are reused
  const out = { rgb: new Uint8Array(30), shape: new Uint8Array(10) };
  assert.equal(metricColors(f, 'layer', t, out).rgb, out.rgb);
});

test('picking id codec round-trips through RGBA8 and 0 means nothing', () => {
  for (const i of [0, 1, 255, 256, 65535, 99999, 16777214]) {
    const [r, g, b, a] = encodeId(i);
    for (const c of [r, g, b, a]) assert.ok(Number.isInteger(c) && c >= 0 && c <= 255);
    assert.equal(decodeId(r, g, b, a), i);
  }
  assert.equal(decodeId(0, 0, 0, 0), -1);
  assert.equal(decodeId(0, 0, 0, 255), -1);
});
