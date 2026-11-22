import test from 'node:test';
import assert from 'node:assert/strict';
import { advanceSimulationClock, probeTileRect, scenarioFrame, summarizeSignalFrame } from '../../neuralmap/web/src/simulation.js';

test('signal summary uses measured activations and positive gradients', () => {
  const graph = { nodes: [{ id: 'a' }, { id: 'b' }, { id: 'missing' }] };
  const frame = { layers: {
    a: { unit_act: [1, 3], grad_norm: 1e-3 },
    b: { unit_act: [0, 0], grad_norm: 1e-5 },
  } };
  const s = summarizeSignalFrame(frame, graph);
  assert.equal(s.layers, 3);
  assert.equal(s.activeLayers, 1);
  assert.equal(s.meanActivation, 1);
  assert.equal(s.medianGradient, 1e-5);
  assert.equal(s.strongestLayer, 'a');
});

test('simulation clock emits deterministically and caps background bursts', () => {
  assert.deepEqual(advanceSimulationClock(0.25, 0.5, 1.5), { count: 1, clock: 0 });
  assert.deepEqual(advanceSimulationClock(0, 10, 2), { count: 3, clock: 0 });
  assert.deepEqual(advanceSimulationClock(0.2, -1, 2), { count: 0, clock: 0.2 });
});

test('input deck crops exact probe-sheet tiles without calibration guesses', () => {
  const sheet = { tile_w: 28, tile_h: 32, cols: 16, rows: 4, count: 64 };
  assert.deepEqual(probeTileRect(sheet, 0), { x: 0, y: 0, width: 28, height: 32 });
  assert.deepEqual(probeTileRect(sheet, 17), { x: 28, y: 32, width: 28, height: 32 });
  assert.equal(probeTileRect(sheet, 64), null);
});

test('what-if scenarios never mutate measured frame evidence', () => {
  const graph = { nodes: [{ id: 'a' }, { id: 'b' }, { id: 'c' }] };
  const frame = { layers: {
    a: { unit_act: [1, 2], grad_norm: 1 }, b: { unit_act: [3], grad_norm: 2 }, c: { unit_act: [4], grad_norm: 3 },
  } };
  const dead = scenarioFrame(frame, graph, 'dead_path');
  assert.deepEqual(dead.layers.b.unit_act, [0]);
  assert.deepEqual(frame.layers.b.unit_act, [3]);
  assert.equal(dead.simulation.hypothetical, true);
  const surge = scenarioFrame(frame, graph, 'surge');
  assert.ok(surge.layers.c.unit_act[0] > frame.layers.c.unit_act[0]);
  const vanish = scenarioFrame(frame, graph, 'vanishing');
  const explode = scenarioFrame(frame, graph, 'exploding');
  assert.ok(vanish.layers.a.grad_norm < frame.layers.a.grad_norm);
  assert.ok(explode.layers.c.grad_norm > frame.layers.c.grad_norm);
  assert.equal(scenarioFrame(frame, graph, 'measured'), frame);
});
