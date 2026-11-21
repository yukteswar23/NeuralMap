// node --test tests/web/derived.test.mjs — throughput readout and top-k near-duplicate collapsing.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { throughput, sameSample, dedupTopk } from '../../neuralmap/web/src/series.js';

const fr = (step, t) => ({ step, t, layers: {} });

test('throughput is steps per second over the recent window up to the cursor', () => {
  const frames = Array.from({ length: 30 }, (_, i) => fr(i * 10, 100 + i * 0.5));   // 10 steps / 0.5 s
  assert.equal(throughput(frames), 20);
  assert.equal(throughput(frames, 5), 20);
  // window: a slow early phase outside the last 10 frames does not count
  const mixed = [fr(0, 0), fr(10, 100), ...Array.from({ length: 10 }, (_, i) => fr(20 + i * 10, 200 + i))];
  assert.equal(throughput(mixed), 10);
  assert.equal(throughput(mixed, mixed.length - 1, 3), 10);
});

test('throughput is null when it cannot be computed', () => {
  assert.equal(throughput([]), null);
  assert.equal(throughput([fr(0, 1)]), null);
  assert.equal(throughput([fr(0, undefined), fr(10, null)]), null);   // replay without wall times
  assert.equal(throughput([fr(0, 5), fr(10, 5)]), null);              // no elapsed time
  assert.equal(throughput([fr(0, 1), fr(10, NaN), fr(20, 3)]), 10);   // non-finite t skipped
});

test('sameSample: equal, substring and shifted overlapping windows', () => {
  const a = 'mbryological relations, their geographical distribution, geologi';
  const b = 'yological relations, their geographical distribution, geological';
  assert.ok(sameSample(a, a));
  assert.ok(sameSample(a, b) && sameSample(b, a));                     // shift by 2
  assert.ok(sameSample('relations, their', a));                         // substring
  assert.ok(!sameSample(a, 'e geological relations of the present to the past inhabitants of'));
  assert.ok(!sameSample('abcdef', 'efghij'));                           // small overlap only
  assert.ok(sameSample([1, 2, 3], [1, 2, 3]) && !sameSample([1, 2, 3], [1, 2, 4]));
  assert.ok(sameSample({ image: 'QUJD' }, { image: 'QUJD' }));
  assert.ok(!sameSample('', 'x'));
});

test('dedupTopk keeps the highest-valued entry of each near-duplicate group, sorted by value', () => {
  const s1 = 'sh this Abstract. I have more especially been induced to do this';
  const e = [
    { value: 5.57, step: 460, sample: s1 },
    { value: 5.71, step: 400, sample: s1 },
    { value: 5.35, step: 440, sample: 'mbryological relations, their geographical distribution, geologi' },
    { value: 5.25, step: 590, sample: s1 },
    { value: 5.11, step: 370, sample: 'yological relations, their geographical distribution, geological' },
    { value: 5.17, step: 220, sample: 'ly finished; but as it will take me many more years to complete ' },
  ];
  const d = dedupTopk(e);
  assert.deepEqual(d.map((x) => [x.value, x.step]), [[5.71, 400], [5.35, 440], [5.17, 220]]);
  assert.deepEqual(dedupTopk(undefined), []);
  assert.equal(e[0].value, 5.57, 'input untouched');
});
