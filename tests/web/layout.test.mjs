// node --test tests/web/layout.test.mjs — tower spacing: wide layers must not bury the narrow layer below.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeLayout, gapBetween, footprint, SPACING } from '../../neuralmap/web/src/layout.js';

test('layers of similar width keep the base spacing', () => {
  assert.equal(gapBetween({ w: 8, h: 1.92 }, { w: 8, h: 1.92 }), SPACING);
  assert.equal(gapBetween({ w: 4, h: 0.4 }, { w: 10, h: 1.92 }), SPACING);   // narrow above wide: always visible
});

test('a wide layer above a narrow one gets a larger gap (mnist fc1 -> fc2)', () => {
  const graph = { nodes: [
    { id: 'fc1', kind: 'linear', n_units: 128, depth: 0 },
    { id: 'fc2', kind: 'linear', n_units: 10, depth: 1 },
  ], edges: [] };
  const L = computeLayout(graph);
  const a = L.get('fc1'), b = L.get('fc2');
  const dy = a.y - b.y;
  assert.ok(dy > SPACING + 1.5, `gap ${dy}`);
  // the narrow box's front corner protrudes below the wide one's in isometric screen space
  const el = Math.atan(0.82 / Math.SQRT2);
  const low = (box) => box.y * Math.cos(el) - (box.h / 2) * Math.cos(el) - Math.SQRT2 * (box.w / 2) * Math.sin(el);
  assert.ok(low(a) - low(b) >= 2 * Math.cos(el), `protrusion ${low(a) - low(b)}`);
  assert.equal(L.bounds.min.y, b.y - 1);
});

test('layout order follows depth and y decreases monotonically', () => {
  const nodes = Array.from({ length: 6 }, (_, i) => ({ id: `l${i}`, kind: i % 2 ? 'norm' : 'linear', n_units: i % 3 ? 16 : 256, depth: 5 - i }));
  const L = computeLayout({ nodes, edges: [] });
  assert.deepEqual(L.order, ['l5', 'l4', 'l3', 'l2', 'l1', 'l0']);
  const ys = L.order.map((id) => L.get(id).y);
  for (let i = 1; i < ys.length; i++) assert.ok(ys[i] <= ys[i - 1] - SPACING + 1e-9);
  assert.ok(footprint({ n_units: 1e6, kind: 'linear' }) <= 10);
});
