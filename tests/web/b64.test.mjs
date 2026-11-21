// node --test: allocation-free thumbnail decoder matches Buffer's base64 decoding.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { decodeB64Into } from '../../neuralmap/web/src/b64.js';

test('decodeB64Into matches Buffer for 16x16 uint8 thumbnails', () => {
  const out = new Uint8Array(256);
  for (let seed = 1; seed < 50; seed++) {
    const src = Uint8Array.from({ length: 256 }, (_, i) => (i * 7919 * seed + seed * 31) & 255);
    const b64 = Buffer.from(src).toString('base64');
    assert.equal(decodeB64Into(b64, out), 256);
    assert.deepEqual(out, src);
  }
});

test('decodeB64Into never writes past the buffer and skips padding', () => {
  const out = new Uint8Array(4);
  assert.equal(decodeB64Into(Buffer.from([1, 2, 3, 4, 5, 6]).toString('base64'), out), 4);
  assert.deepEqual([...out], [1, 2, 3, 4]);
  const two = new Uint8Array(2);
  assert.equal(decodeB64Into('AQI=', two), 2);
  assert.deepEqual([...two], [1, 2]);
});
