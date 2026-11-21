import test from 'node:test';
import assert from 'node:assert/strict';
import { advanceSimulationClock, probeTileRect, summarizeSignalFrame } from '../../neuralmap/web/src/simulation.js';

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
