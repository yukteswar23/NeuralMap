import { test } from 'node:test';
import assert from 'node:assert/strict';
import { supportCover, sheetCrop, annotationRow } from '../../neuralmap/web/src/imagepanel.js';

test('support-cover query matches brute force and sorts by probe activity', () => {
  const n = 4, box = new Uint16Array(n * 12), metrics = new Float32Array(n * 4);
  const set = (i, j, b) => box.set(b, i * 12 + j * 4);
  set(0, 0, [0, 0, 4, 4]); set(1, 1, [2, 2, 6, 6]); set(2, 0, [8, 8, 10, 10]);
  metrics[0] = .2; metrics[4] = .8; metrics[8] = 1; metrics[12] = .5;
  assert.deepEqual(supportCover(box, metrics, 3, 3), [{ index: 1, weight: Math.fround(.8) }, { index: 0, weight: Math.fround(.2) }]);
  assert.deepEqual(supportCover(box, metrics, 7, 7), []);
});

test('crop math maps probe sample ids into the sheet grid', () => {
  const sheet = { tile_h: 28, tile_w: 32, cols: 10, rows: 3, count: 25 };
  assert.deepEqual(sheetCrop(sheet, 23), { x: 96, y: 56, width: 32, height: 28 });
  assert.equal(sheetCrop(sheet, 25), null);
});

test('annotation pin placement resolves canonical neuron ids', () => {
  const frame = { n: 3, layer: new Uint16Array([0, 1, 1]), index: new Uint32Array([0, 2, 7]), meta: { layers: [{ id: 'a' }, { id: 'b' }] } };
  assert.equal(annotationRow({ target: { neuron: 'b:7' } }, frame), 2);
  assert.equal(annotationRow({ target: { neuron: 'b:8' } }, frame), -1);
});
