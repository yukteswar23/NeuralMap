// node --test tests/web/  — when the signal flow may emit particles (pure rule, wired through main.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { shouldPulse } from '../../neuralmap/web/src/pulse.js';
import { Store } from '../../neuralmap/web/src/store.js';

const frame = (step) => ({ step, layers: { a: { unit_act: [1, 2], grad_norm: 1 } }, alerts: [] });

test('a single new live frame pulses; the first frame (no previous cursor) does not', () => {
  assert.equal(shouldPulse({ source: 'live', prev: 4, cursor: 5 }), true);
  assert.equal(shouldPulse({ source: 'live', prev: -1, cursor: 0 }), false);
  assert.equal(shouldPulse({ source: 'live', prev: 5, cursor: 5 }), false);
  assert.equal(shouldPulse({ source: 'live', prev: 3, cursor: 5 }), false);   // not one step of time
});

test('replay pulses only for a single step, in either direction', () => {
  assert.equal(shouldPulse({ source: 'user', prev: 10, cursor: 11 }), true);
  assert.equal(shouldPulse({ source: 'user', prev: 10, cursor: 9 }), true);
  assert.equal(shouldPulse({ source: 'user', prev: 10, cursor: 12 }), false);
  assert.equal(shouldPulse({ source: 'user', prev: 10, cursor: 10 }), false);
  assert.equal(shouldPulse({ source: 'user', prev: 0, cursor: 99 }), false);
});

test('bulk loads, gap fills, replacements and follow jumps never pulse', () => {
  for (const source of ['bulk', 'replace', 'follow']) {
    assert.equal(shouldPulse({ source, prev: 4, cursor: 5 }), false, source);
  }
  assert.equal(shouldPulse({ source: 'user', prev: 4, cursor: 5, hasFrame: false }), false);
});

test('driven by real Store cursor events: only single steps pulse', () => {
  const s = new Store();
  s.setMeta({}, true);                                   // live, following
  const pulses = [];
  s.addEventListener('cursor', (e) => pulses.push([e.detail.source, shouldPulse({ ...e.detail, hasFrame: !!e.detail.frame })]));
  s.setFrames([0, 1, 2, 3].map((i) => frame(i * 10)));  // initial bulk load
  s.addFrame(frame(40));                                 // one live frame
  s.setFrames([frame(50), frame(60), frame(70)]);        // gap fill while following
  s.setCursor(2);                                        // scrub jump
  s.setCursor(3);                                        // single scrub step
  s.setFollow(true);                                     // jump back to newest
  assert.deepEqual(pulses, [['bulk', false], ['live', true], ['bulk', false], ['user', false], ['user', true], ['follow', false]]);
});
