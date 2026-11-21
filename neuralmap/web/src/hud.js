// Top-left instrument block: brand + theme toggle, model / params, mode (live / replay / playing ...), step,
// loss with a 120x24 sparkline, speed (steps/s over the last 10 frames up to the cursor, from frame wall
// time t), frames, the visual-encoding legend (maths typeset by KaTeX) and the alert feed (last 6 up to the
// cursor; click one to jump there). Redraws only on store / theme events, coalesced to one update per frame.

import { prepCanvas, fmtNum, texHtml, STYLE } from './charts.js';
import { themeEvents, currentTheme, nextTheme } from './theme.js';
import { lossPoints, envelope, recentAlerts, escapeHtml, throughput } from './series.js';

const ALERT_NAME = {
  dead: 'Dead units', saturated: 'Saturated', vanishing_grad: 'Vanishing ∇', exploding_grad: 'Exploding ∇',
  stalled: 'Stalled', loss_spike: 'Loss spike', nonfinite_loss: 'Non-finite loss',
};
export const alertName = (k) => ALERT_NAME[k] ?? String(k ?? 'alert').replace(/_/g, ' ');

function fmtParams(n) {
  if (!Number.isFinite(n)) return '—';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

const SPARK_W = 120, SPARK_H = 24;

export class Hud {
  constructor(el, store) {
    this.el = el;
    this.store = store;
    this.link = store.live ? 'live' : 'replay';
    this.playing = false;
    this._raf = 0;
    this._dirty = { model: true, data: true };
    this._env = [];
    el.classList.add('hud');
    el.innerHTML = `
      <div class="brand-row"><div class="brand">NeuralMap</div>
        <button class="theme-btn" type="button" title="Toggle light / dark theme (T)" aria-label="toggle theme"><i class="tb-icon"></i><span class="tb-label"></span></button></div>
      <div class="model">—</div>
      <div class="sub">&nbsp;</div>
      <dl class="read">
        <dt>Mode</dt><dd class="mode">—</dd>
        <dt>Params</dt><dd class="params num">—</dd>
        <dt>Step</dt><dd class="num"><span class="step">—</span><span class="dim last"></span></dd>
        <dt>Loss</dt><dd class="lossrow"><span class="loss num">—</span><canvas class="spark" width="${SPARK_W}" height="${SPARK_H}"></canvas></dd>
        <dt>Speed</dt><dd class="tput">—</dd>
        <dt>Frames</dt><dd><span class="frames num">0</span><span class="dim every"></span></dd>
      </dl>
      <div class="sec enc">Encoding</div>
      <div class="legend">
        <div class="ramp-row"><span class="lg-ramp"></span></div>
        <div class="ramp-lab"><span>0</span><span>${texHtml('unit mean $|a|$')}</span><span>run max</span></div>
        <div class="lg"><i class="sw dot f"></i>forward · activation</div>
        <div class="lg"><i class="sw dot b"></i>${texHtml('backward · $\\|\\nabla W\\|$')}</div>
        <div class="lg"><i class="sw arc"></i>skip edge</div>
        <div class="lg"><i class="sw box g"></i>dead unit</div>
        <div class="lg"><i class="sw box sel"></i>selected</div>
        <div class="lg"><i class="sw box al"></i>alert</div>
        <div class="lg"><i class="sw box dash"></i>not recorded</div>
        <div class="lg cats"><i class="sw cat"></i>layer colour</div>
      </div>
      <div class="sec">Alerts <span class="dim nalerts"></span></div>
      <ol class="alerts"></ol>`;
    const q = (s) => el.querySelector(s);
    this.$ = {
      model: q('.model'), sub: q('.sub'), mode: q('.mode'), params: q('.params'), step: q('.step'),
      last: q('.last'), tput: q('.tput'), loss: q('.loss'), spark: q('.spark'), frames: q('.frames'), every: q('.every'),
      alerts: q('.alerts'), nalerts: q('.nalerts'), themeBtn: q('.theme-btn'), themeLabel: q('.tb-label'),
    };
    this._toggle = null;
    this.$.themeBtn.addEventListener('click', () => this._toggle?.());
    this.$.alerts.addEventListener('click', (e) => {
      const li = e.target.closest('li[data-step]');
      if (!li) return;
      const step = Number(li.dataset.step);
      const i = store.frames.findIndex((f) => f.step === step);
      if (i >= 0) store.setCursor(i);
      if (li.dataset.layer) store.select(li.dataset.layer, null);
    });
    const data = () => { this._dirty.data = true; this._schedule(); };
    store.addEventListener('graph', () => { this._dirty.model = true; this._schedule(); });
    store.addEventListener('frames', data);
    store.addEventListener('frame', data);
    store.addEventListener('cursor', () => this._schedule());
    store.addEventListener('follow', () => this._schedule());      // mode: live <-> live · paused
    themeEvents.addEventListener('theme', () => this._schedule());
    this._schedule();
  }

  /** fn() when the theme button is pressed (main.js applies the next theme). */
  onThemeToggle(fn) { this._toggle = fn; }

  /** Link state from the data client: 'live' | 'replay' | 'connecting' | 'reconnecting' | 'degraded'. */
  setLink(state) { if (state !== this.link) { this.link = state; this._schedule(); } }
  setPlaying(on) { if (on !== this.playing) { this.playing = on; this._schedule(); } }

  _schedule() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; this._render(); });
  }

  _render() {
    const s = this.store, $ = this.$;
    if (this._dirty.model) {
      this._dirty.model = false;
      const g = s.graph;
      $.model.textContent = g?.model_name ?? s.meta?.model ?? '—';
      $.sub.textContent = g ? `${g.nodes.length} layers · ${g.framework ?? s.meta?.framework ?? ''}` : 'waiting for graph';
      $.params.textContent = g ? fmtParams(g.param_count) : '—';
    }
    // mode
    let mode, cls = '';
    if (this.link === 'reconnecting') { mode = 'Reconnecting'; cls = 'warn'; }
    else if (this.link === 'connecting') { mode = 'Connecting'; cls = 'dim'; }
    else if (s.live && this.link === 'ended') { mode = s.follow ? 'Finished' : 'Finished · paused'; }
    else if (s.live) { mode = s.follow ? 'Live' : 'Live · paused'; cls = s.follow ? 'live' : 'warn'; if (this.link === 'degraded') { mode = 'Live · recovering'; cls = 'warn'; } }
    else { mode = this.playing ? 'Replay · playing' : 'Replay'; }
    $.mode.textContent = mode;
    $.mode.className = `mode ${cls}`;

    const fr = s.frames, f = s.current();
    $.step.textContent = f ? String(f.step) : '—';
    $.last.textContent = fr.length ? ` / ${fr[fr.length - 1].step}` : '';
    $.frames.textContent = String(fr.length);
    $.every.textContent = s.meta?.every ? ` · every ${s.meta.every}` : '';
    $.loss.textContent = f ? fmtNum(f.loss, 4) : '—';
    const sps = throughput(fr, s.cursor);              // recent window up to the cursor; null -> —
    $.tput.textContent = sps === null ? '—' : `${fmtNum(sps, 3)} steps/s`;
    const next = nextTheme();
    $.themeLabel.textContent = next === 'dark' ? 'Dark' : 'Light';
    $.themeBtn.dataset.theme = currentTheme();
    if (this._dirty.data) {
      this._dirty.data = false;
      this._env = envelope(lossPoints(fr), SPARK_W - 4);
    }
    this._drawSpark(f);
    this._renderAlerts();
  }

  _drawSpark(f) {
    const { ctx, w, h } = prepCanvas(this.$.spark);
    const env = this._env;
    if (env.length < 2) {
      ctx.fillStyle = STYLE.grid;
      ctx.fillRect(2, Math.round(h / 2), w - 4, 1);
      return;
    }
    let lo = Infinity, hi = -Infinity;
    for (const e of env) { if (e.lo < lo) lo = e.lo; if (e.hi > hi) hi = e.hi; }
    const x0 = env[0].x, x1 = env[env.length - 1].x;
    const X = (v) => 2 + ((v - x0) / Math.max(1e-12, x1 - x0)) * (w - 4);
    const Y = (v) => (hi > lo ? h - 3 - ((v - lo) / (hi - lo)) * (h - 6) : h / 2);
    ctx.strokeStyle = STYLE.ink;
    ctx.lineWidth = 1;
    ctx.beginPath();
    env.forEach((e, i) => {
      const px = X(e.x);
      if (i) ctx.lineTo(px, Y(e.hi)); else ctx.moveTo(px, Y(e.hi));
      if (e.lo !== e.hi) { ctx.lineTo(px, Y(e.lo)); ctx.moveTo(px, Y(e.hi)); }
    });
    ctx.stroke();
    if (f && Number.isFinite(f.loss)) {
      const px = X(f.step), py = Y(f.loss);
      ctx.fillStyle = STYLE.grid;
      ctx.fillRect(Math.round(px), 0, 1, h);
      ctx.fillStyle = STYLE.cursor;
      ctx.beginPath(); ctx.arc(px, py, 2, 0, Math.PI * 2); ctx.fill();
    }
  }

  _renderAlerts() {
    const s = this.store;
    const list = recentAlerts(s.frames, s.cursor, 6);
    const key = list.map((a) => `${a.step}|${a.layer}|${a.kind}`).join(';');
    if (key === this._alertKey) return;                // DOM untouched unless the feed changed
    this._alertKey = key;
    this.$.nalerts.textContent = list.length ? '' : '· none up to this step';
    this.$.alerts.innerHTML = list.map((a) => `
      <li data-step="${escapeHtml(a.step)}" data-layer="${escapeHtml(a.layer ?? '')}" title="${escapeHtml(a.message ?? '')}">
        <span class="a-step">${escapeHtml(a.step)}</span><span class="a-kind">${escapeHtml(alertName(a.kind))}</span><span class="a-layer">${escapeHtml(a.layer ?? 'model')}</span>
      </li>`).join('');
  }
}
