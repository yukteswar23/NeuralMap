// Bottom transport bar: play/pause, a step-axis scrubber (canvas: faint loss trace, alert ticks, accent
// cursor; colours from the theme), the step readout and a LIVE button that re-enables follow.
// Keyboard: space play/pause, ← / → one frame (shift or PageUp / PageDown: 10), Home / End, L live,
// T theme (handled by main.js).
// The scrubber is a focusable ARIA slider (Tab to it); the keys work globally and while it is focused.
// Replay "play" advances the cursor at PLAY_FPS; each step is a 'user' cursor move of +1 (pulses).

import { prepCanvas, niceTicks, fmtTick, STYLE } from './charts.js';
import { themeEvents, withAlpha } from './theme.js';
import { lossPoints, envelope } from './series.js';

export const PLAY_FPS = 8;

/**
 * Map a keydown to a transport action, or null. Pure (tests): takes {key, shiftKey, ctrlKey, metaKey,
 * altKey, target}. Keys typed into text fields and chorded shortcuts are left to the browser.
 *   -> {type:'toggle'} | {type:'step', delta} | {type:'home'} | {type:'end'} | {type:'live'} | {type:'escape'}
 *      | {type:'theme'}
 */
export function keyAction(e) {
  if (!e || e.ctrlKey || e.metaKey || e.altKey) return null;
  const t = e.target;
  const tag = t?.tagName?.toLowerCase?.() ?? '';
  if (tag === 'textarea' || tag === 'select' || t?.isContentEditable) return null;
  if (tag === 'input' && !['range', 'button', 'checkbox'].includes(String(t.type ?? '').toLowerCase())) return null;
  switch (e.key) {
    case ' ': case 'Spacebar': return { type: 'toggle' };
    case 'ArrowLeft': return { type: 'step', delta: e.shiftKey ? -10 : -1 };
    case 'ArrowRight': return { type: 'step', delta: e.shiftKey ? 10 : 1 };
    case 'PageDown': return { type: 'step', delta: -10 };
    case 'PageUp': return { type: 'step', delta: 10 };
    case 'Home': return { type: 'home' };
    case 'End': return { type: 'end' };
    case 'l': case 'L': return { type: 'live' };
    case 't': case 'T': return { type: 'theme' };
    case 'Escape': case 'Esc': return { type: 'escape' };
    default: return null;
  }
}

/** Replay transport: advances the cursor at PLAY_FPS; each step is a 'user' cursor move (pulses). */
export class Player {
  constructor(store) { this.store = store; this.timer = null; this.onChange = () => {}; }
  get playing() { return this.timer !== null; }
  play() {
    if (this.playing || !this.store.frames.length) return;
    if (this.store.cursor >= this.store.frames.length - 1) this.store.setCursor(0);
    this.timer = setInterval(() => {
      const s = this.store;
      if (s.cursor >= s.frames.length - 1) { this.pause(); return; }
      s.setCursor(s.cursor + 1);
    }, 1000 / PLAY_FPS);
    this.onChange();
  }
  pause() { if (this.timer) { clearInterval(this.timer); this.timer = null; this.onChange(); } }
  toggle() { if (this.playing) this.pause(); else this.play(); }
}

const PAD = 10;          // horizontal inset of the scrubber axis inside its canvas (CSS px)

export class Timeline {
  constructor(el, store) {
    this.el = el;
    this.store = store;
    this.player = new Player(store);
    this._onChange = new Set();
    this.player.onChange = () => { this._sync(); for (const fn of this._onChange) fn(); };
    this._raf = 0;
    this._dirtyData = true;
    this._loss = null;          // cached loss envelope (recomputed when frames change)

    el.classList.add('timeline');
    el.innerHTML = `
      <button class="tl-play" type="button" title="play / pause  (space)" aria-label="play"></button>
      <div class="tl-read">
        <div class="tl-step"><span class="k">Step</span><span class="v">—</span></div>
        <div class="tl-idx">— / —</div>
      </div>
      <div class="tl-track" role="slider" tabindex="0" aria-label="training step (frame)" aria-valuemin="0" aria-orientation="horizontal">
        <canvas class="tl-canvas"></canvas>
      </div>
      <button class="tl-live" type="button" title="follow the newest frame  (L)">LIVE</button>
      <div class="tl-keys"><b>Space</b> play <b>←→</b> step <b>L</b> live <b>T</b> theme <b>Esc</b> close</div>`;
    this.$play = el.querySelector('.tl-play');
    this.$step = el.querySelector('.tl-step .v');
    this.$idx = el.querySelector('.tl-idx');
    this.$track = el.querySelector('.tl-track');
    this.$canvas = el.querySelector('.tl-canvas');
    this.$live = el.querySelector('.tl-live');

    this.$play.addEventListener('click', () => this.toggle());
    this.$live.addEventListener('click', () => this.goLive());
    this.$track.addEventListener('pointerdown', (e) => this._scrub(e, true));
    this.$track.addEventListener('pointermove', (e) => { if (this._drag) this._scrub(e, false); });
    const end = (e) => { if (this._drag) { this._drag = false; this.$track.releasePointerCapture?.(e.pointerId); } };
    this.$track.addEventListener('pointerup', end);
    this.$track.addEventListener('pointercancel', end);

    this._key = (e) => {
      const a = keyAction(e);
      if (!a || a.type === 'escape' || a.type === 'theme') return;
      e.preventDefault();
      if (a.type === 'toggle') this.toggle();
      else if (a.type === 'step') this.step(a.delta);
      else if (a.type === 'home') { this.player.pause(); store.setCursor(0); }
      else if (a.type === 'end') { this.player.pause(); store.setCursor(store.frames.length - 1); }
      else if (a.type === 'live') this.goLive();
    };
    window.addEventListener('keydown', this._key);
    // A focused <button> (e.g. LIVE after a click) is activated by space on keyup in some browsers even when
    // keydown was handled: swallow that keyup so space never toggles twice.
    window.addEventListener('keyup', (e) => {
      if ((e.key === ' ' || e.key === 'Spacebar') && e.target?.tagName === 'BUTTON' && keyAction(e)) e.preventDefault();
    });

    const data = () => { this._dirtyData = true; this._schedule(); };
    store.addEventListener('frames', data);
    store.addEventListener('frame', data);
    store.addEventListener('graph', data);
    store.addEventListener('cursor', () => this._schedule());
    store.addEventListener('follow', () => this._schedule());
    themeEvents.addEventListener('theme', () => this._schedule());
    if (typeof ResizeObserver !== 'undefined') {
      this._ro = new ResizeObserver(() => this._schedule());
      this._ro.observe(this.$track);
    } else window.addEventListener('resize', () => this._schedule());
    this._sync();
  }

  /** fn() when play state changes (HUD mode readout). */
  onChange(fn) { this._onChange.add(fn); }

  /** Space: replay -> play/pause; live -> toggle follow (pause freezes on the current frame). */
  toggle() {
    const s = this.store;
    if (s.live) s.setFollow(!s.follow);
    else this.player.toggle();
    this._sync();
  }

  step(delta) {
    const s = this.store;
    if (!s.frames.length) return;
    this.player.pause();
    s.setCursor(s.cursor + delta);
  }

  goLive() {
    if (!this.store.live) return;
    this.player.pause();
    this.store.setFollow(true);
    this._sync();
  }

  _xToIndex(clientX) {
    const r = this.$track.getBoundingClientRect();
    const fr = this.store.frames;
    if (!fr.length) return -1;
    const s0 = fr[0].step, s1 = fr[fr.length - 1].step;
    const t = Math.max(0, Math.min(1, (clientX - r.left - PAD) / Math.max(1, r.width - 2 * PAD)));
    const target = s0 + t * (s1 - s0);
    let lo = 0, hi = fr.length - 1;            // nearest frame by step (binary search)
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (fr[m].step <= target) lo = m; else hi = m; }
    return Math.abs(fr[hi].step - target) < Math.abs(fr[lo].step - target) ? hi : lo;
  }

  _scrub(e, start) {
    if (start) {
      if (e.button !== 0) return;
      this._drag = true;
      this.$track.setPointerCapture?.(e.pointerId);
      this.player.pause();
    }
    const i = this._xToIndex(e.clientX);
    if (i >= 0 && i !== this.store.cursor) this.store.setCursor(i);
  }

  _schedule() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; this._sync(); this._draw(); });
  }

  _sync() {
    const s = this.store;
    const f = s.current();
    const n = s.frames.length;
    this.$step.textContent = f ? String(f.step) : '—';
    this.$idx.textContent = n ? `frame ${s.cursor + 1} / ${n}` : 'no frames';
    const playing = s.live ? s.follow : this.player.playing;
    this.$play.classList.toggle('on', playing);
    this.$play.setAttribute('aria-label', playing ? 'pause' : 'play');
    this.$live.hidden = !s.live;
    this.$live.classList.toggle('on', s.live && s.follow);
    const behind = s.live && !s.follow && n ? n - 1 - s.cursor : 0;
    this.$live.classList.toggle('behind', behind > 0);
    this.$live.textContent = behind > 0 ? `LIVE +${behind}` : 'LIVE';
    this.$track.setAttribute('aria-valuemax', String(Math.max(0, n - 1)));
    this.$track.setAttribute('aria-valuenow', String(Math.max(0, s.cursor)));
    this.$track.setAttribute('aria-valuetext', f ? `step ${f.step} (frame ${s.cursor + 1} of ${n})` : 'no frames');
    this.el.classList.toggle('empty', !n);
  }

  _draw() {
    const { ctx, w, dpr } = prepCanvas(this.$canvas);
    const fr = this.store.frames;
    const x0 = PAD, x1 = w - PAD;
    const base = 21;                                   // scrubber baseline (CSS px)
    const snap = (v) => (Math.round(v * dpr) + 0.5) / dpr;
    ctx.lineWidth = 1 / dpr * Math.max(1, Math.round(dpr));
    if (!fr.length) {
      ctx.strokeStyle = STYLE.grid;
      ctx.beginPath(); ctx.moveTo(x0, snap(base)); ctx.lineTo(x1, snap(base)); ctx.stroke();
      ctx.fillStyle = STYLE.empty; ctx.textAlign = 'center';
      ctx.font = STYLE.small;
      ctx.fillText('No frames yet', w / 2, base + 11);
      return;
    }
    const s0 = fr[0].step, s1 = fr[fr.length - 1].step;
    const x = (s) => (s1 === s0 ? x0 : x0 + ((s - s0) / (s1 - s0)) * (x1 - x0));

    // faint loss trace above the baseline (min/max envelope per pixel)
    if (this._dirtyData || !this._loss) {
      this._loss = envelope(lossPoints(fr), Math.max(1, Math.round(x1 - x0)));
      this._dirtyData = false;
    }
    const env = this._loss;
    if (env.length > 1) {
      let lo = Infinity, hi = -Infinity;
      for (const e of env) { if (e.lo < lo) lo = e.lo; if (e.hi > hi) hi = e.hi; }
      const yy = (v) => (hi > lo ? base - 3 - ((v - lo) / (hi - lo)) * 14 : base - 10);
      ctx.strokeStyle = withAlpha(STYLE.ink2, 0.45);
      ctx.beginPath();
      env.forEach((e, i) => { const px = x(e.x); if (i) ctx.lineTo(px, yy(e.hi)); else ctx.moveTo(px, yy(e.hi)); });
      ctx.stroke();
    }
    // baseline + played part
    const c = this.store.cursor;
    const cx = x(fr[Math.max(0, c)].step);
    ctx.strokeStyle = STYLE.grid;
    ctx.beginPath(); ctx.moveTo(x0, snap(base)); ctx.lineTo(x1, snap(base)); ctx.stroke();
    ctx.strokeStyle = STYLE.ink;
    ctx.beginPath(); ctx.moveTo(x0, snap(base)); ctx.lineTo(cx, snap(base)); ctx.stroke();
    // step axis: nice ticks + labels
    const t = niceTicks(s0, s1 === s0 ? s0 + 1 : s1, 7);
    ctx.font = STYLE.font;
    ctx.fillStyle = STYLE.ink2;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.strokeStyle = STYLE.ink2;
    ctx.beginPath();
    let last = -Infinity;
    for (const v of t?.ticks ?? []) {
      if (v < s0 || v > s1) continue;
      const px = snap(x(v));
      ctx.moveTo(px, base + 1); ctx.lineTo(px, base + 4);
      const s = fmtTick(v, t.step);
      const tw = ctx.measureText(s).width;
      const ax = Math.min(Math.max(px, x0 + tw / 2 - PAD + 1), w - tw / 2 - 1);
      if (ax - tw / 2 > last + 8) { ctx.fillText(s, ax, base + 6); last = ax + tw / 2; }
    }
    ctx.stroke();
    // alert ticks above the baseline
    ctx.fillStyle = STYLE.alert;
    for (const f of fr) {
      if (!f.alerts?.length) continue;
      ctx.fillRect(Math.round(x(f.step) * dpr) / dpr - 1, base - 9, 2, 7);
    }
    // cursor: accent hairline + handle
    ctx.fillStyle = STYLE.cursor;
    ctx.fillRect(Math.round(cx * dpr) / dpr - 1, base - 12, 2, 16);
    ctx.beginPath();
    ctx.moveTo(cx - 4, base - 16); ctx.lineTo(cx + 4, base - 16); ctx.lineTo(cx, base - 11.5); ctx.closePath();
    ctx.fill();
  }
}
