import { test } from 'node:test';
import assert from 'node:assert/strict';
import { NO_NEURON, parseNeuronSearch, neuronRow, nearestNeighbors, edgeNeighborhood, aggregateBundles } from '../../neuralmap/web/src/atlasui.js';

test('search parser accepts canonical layer:index and rejects ambiguous input', () => {
  assert.deepEqual(parseNeuronSearch(' blocks.0.attn: 17 '), { layer: 'blocks.0.attn', index: 17 });
  assert.deepEqual(parseNeuronSearch('layer:with:colon:2'), { layer: 'layer:with:colon', index: 2 });
  for (const s of ['', 'layer', ':2', 'layer:-1', 'layer:1.5', 'layer:x']) assert.equal(parseNeuronSearch(s), null);
});

test('neuronRow uses offsets and falls back safely when rows are reordered', () => {
  const frame = { n: 4, layer: new Uint16Array([0, 0, 1, 1]), index: new Uint32Array([0, 1, 0, 1]),
    meta: { layers: [{ id: 'a', offset: 0, n: 2 }, { id: 'b', offset: 2, n: 2 }] } };
  assert.equal(neuronRow(frame, 'b', 1), 3);
  assert.equal(neuronRow(frame, 'x', 1), -1);
  frame.index = new Uint32Array([1, 0, 1, 0]);
  assert.equal(neuronRow(frame, 'a', 0), 1);
});

test('8-D neighbour search is exact against an independent brute-force result on 5000 points', () => {
  const n = 5000, d = 8, e = new Float32Array(n * d);
  let seed = 123456789;
  for (let i = 0; i < e.length; i++) { seed = (1664525 * seed + 1013904223) >>> 0; e[i] = seed / 2 ** 32; }
  const query = 1937, want = [];
  for (let i = 0; i < n; i++) if (i !== query) {
    let d2 = 0; for (let j = 0; j < d; j++) d2 += (e[query * d + j] - e[i * d + j]) ** 2;
    want.push([i, Math.sqrt(d2)]);
  }
  want.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  const got = nearestNeighbors(e, query, { k: 12 });
  assert.deepEqual(got.map((x) => x.index), want.slice(0, 12).map((x) => x[0]));
  got.forEach((x, i) => assert.ok(Math.abs(x.distance - want[i][1]) < 1e-12));
});

test('two-hop wiring deduplicates edges present in both direction tables', () => {
  const width = 3, n = 5, none = NO_NEURON;
  const incoming = new Uint32Array(n * width).fill(none), outgoing = new Uint32Array(n * width).fill(none);
  const ins = new Float32Array(n * width), outs = new Float32Array(n * width);
  const edge = (a, b, score, slot = 0) => { outgoing[a * width + slot] = b; outs[a * width + slot] = score; incoming[b * width + slot] = a; ins[b * width + slot] = score; };
  edge(0, 1, .4); edge(1, 2, .8); edge(2, 3, .6); edge(2, 4, .2, 1);
  const g = edgeNeighborhood(2, incoming, ins, outgoing, outs, { hops: 2, width, n });
  assert.deepEqual(g.nodes, [0, 1, 2, 3, 4]);
  assert.deepEqual(g.edges.map((e) => [e.source, e.target]), [[0, 1], [1, 2], [2, 3], [2, 4]]);
});

test('bundle aggregation sums scores and counts by directed layer pair', () => {
  const layer = new Uint16Array([0, 0, 1, 1]);
  const ids = new Uint32Array([2, 3, NO_NEURON, 2, NO_NEURON, NO_NEURON, 0, NO_NEURON, NO_NEURON, 1, NO_NEURON, NO_NEURON]);
  const scores = new Float32Array([.5, .25, 0, .75, 0, 0, .4, 0, 0, .2, 0, 0]);
  const b = aggregateBundles(layer, ids, scores);
  assert.equal(b.length, 2);
  assert.deepEqual({ ...b[0], sum: Number(b[0].sum.toFixed(5)), max: Number(b[0].max.toFixed(5)) }, { sourceLayer: 0, targetLayer: 1, sum: 1.5, count: 3, max: .75 });
  assert.deepEqual({ ...b[1], sum: Number(b[1].sum.toFixed(5)), max: Number(b[1].max.toFixed(5)) }, { sourceLayer: 1, targetLayer: 0, sum: .6, count: 2, max: .4 });
});

