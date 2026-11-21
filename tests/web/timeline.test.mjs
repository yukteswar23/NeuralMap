// node --test tests/web/timeline.test.mjs — keyboard mapping and the replay player.
import { test, mock } from 'node:test';
import assert from 'node:assert/strict';
import { keyAction, Player } from '../../neuralmap/web/src/timeline.js';
import { Store } from '../../neuralmap/web/src/store.js';

const k = (key, extra = {}) => keyAction({ key, target: { tagName: 'CANVAS' }, ...extra });

test('keyAction maps the transport keys', () => {
  assert.deepEqual(k(' '), { type: 'toggle' });
  assert.deepEqual(k('ArrowLeft'), { type: 'step', delta: -1 });
  assert.deepEqual(k('ArrowRight'), { type: 'step', delta: 1 });
  assert.deepEqual(k('ArrowRight', { shiftKey: true }), { type: 'step', delta: 10 });
  assert.deepEqual(k('ArrowLeft', { shiftKey: true }), { type: 'step', delta: -10 });
  assert.deepEqual(k('l'), { type: 'live' });
  assert.deepEqual(k('L'), { type: 'live' });
  assert.deepEqual(k('Escape'), { type: 'escape' });
  assert.deepEqual(k('Home'), { type: 'home' });
  assert.deepEqual(k('End'), { type: 'end' });
  assert.deepEqual(k('t'), { type: 'theme' });
  assert.deepEqual(k('T'), { type: 'theme' });
  assert.equal(k('x'), null);
});

test('keyAction leaves chords and text entry to the browser', () => {
  assert.equal(k('l', { ctrlKey: true }), null);
  assert.equal(k('ArrowLeft', { altKey: true }), null);
  assert.equal(k(' ', { metaKey: true }), null);
  assert.equal(keyAction({ key: 'l', target: { tagName: 'INPUT', type: 'text' } }), null);
  assert.equal(keyAction({ key: ' ', target: { tagName: 'TEXTAREA' } }), null);
  assert.equal(keyAction({ key: 'l', target: { tagName: 'DIV', isContentEditable: true } }), null);
  assert.deepEqual(keyAction({ key: 'ArrowRight', target: { tagName: 'INPUT', type: 'range' } }), { type: 'step', delta: 1 });
  assert.deepEqual(keyAction({ key: ' ', target: { tagName: 'BUTTON' } }), { type: 'toggle' });
  assert.equal(keyAction(null), null);
});

test('Player steps the cursor one frame at a time and stops at the end', async () => {
  const s = new Store();
  s.setFrames([0, 10, 20].map((step) => ({ step, layers: {} })));
  s.setCursor(2);
  const moves = [];
  s.addEventListener('cursor', (e) => moves.push([e.detail.prev, e.detail.cursor, e.detail.source]));
  const p = new Player(s);
  let changes = 0;
  p.onChange = () => changes++;
  mock.timers.enable({ apis: ['setInterval'] });  // deterministic: no real-time margin to flake on
  try {
    p.play();                                     // at the end: rewinds to 0 first
    assert.equal(p.playing, true);
    mock.timers.tick(10 * 1000);                  // far past the end
  } finally { mock.timers.reset(); }
  assert.equal(p.playing, false);
  assert.equal(s.cursor, 2);
  assert.deepEqual(moves, [[2, 0, 'user'], [0, 1, 'user'], [1, 2, 'user']]);
  assert.equal(changes, 2);                       // play + auto-pause
});

test('keyAction: PageUp / PageDown step ten frames (focused scrubber slider)', () => {
  assert.deepEqual(k('PageUp'), { type: 'step', delta: 10 });
  assert.deepEqual(k('PageDown'), { type: 'step', delta: -10 });
  assert.deepEqual(keyAction({ key: 'ArrowLeft', target: { tagName: 'DIV' } }), { type: 'step', delta: -1 });
});
