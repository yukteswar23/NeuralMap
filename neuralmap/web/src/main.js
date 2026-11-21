// Entry point: wire DataClient -> Store -> AtlasScene, build one glyph per layer plus the signal flow,
// and drive them from the store's cursor.

import { DataClient, HttpError } from './data.js';
import { Store } from './store.js';
import { computeLayout } from './layout.js';
import { AtlasScene, fmtCount } from './scene.js';
import { createGlyph } from './glyphs.js';
import { SignalFlow } from './flow.js';
import { shouldPulse } from './pulse.js';

const params = new URLSearchParams(location.search);
const token = params.get('token');
const runPath = params.get('run');
const focusId = params.get('select');
const startStep = params.has('step') ? Number(params.get('step')) : null;
const autoplay = params.get('play') === '1';

const PLAY_FPS = 8;                 // replay "play" advances the cursor at ~8 frames/s (brief)
const ALERT_WINDOW = 5;             // an alert stays active for the 5 frames up to the cursor (brief)

const $ = (id) => document.getElementById(id);
const statusEl = $('status');

function setStatus(text, kind = 'info', detail = '') {
  statusEl.className = `status ${kind}`;
  statusEl.innerHTML = '';
  const main = document.createElement('div');
  main.className = 'status-main';
  main.textContent = text;
  statusEl.appendChild(main);
  if (detail) {
    const d = document.createElement('div');
    d.className = 'status-detail';
    d.textContent = detail;
    statusEl.appendChild(d);
  }
}

// readout in the status line once data flows (the full HUD arrives in Task 12)
function setReadout(store, state, playing) {
  const f = store.current();
  const mode = store.live ? (state === 'live' ? 'LIVE' : state.toUpperCase()) : (playing ? 'PLAYING' : 'REPLAY');
  const step = f ? `STEP ${f.step}` : 'NO FRAMES';
  statusEl.className = `status readout ${store.live && state === 'live' ? 'live' : ''}`;
  statusEl.innerHTML = '';
  for (const v of [mode, step, `${store.frames.length} FRAMES`]) {
    const s = document.createElement('span');
    s.textContent = v;
    statusEl.appendChild(s);
  }
}

/** Replay transport: advances the cursor at PLAY_FPS; each step is a 'user' cursor move (pulses). */
class Player {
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

// ------------------------------------------------------------------------------------------------

async function main() {
  const store = new Store();
  const scene = new AtlasScene($('atlas'), store);
  const client = new DataClient({ token, runPath });
  const player = new Player(store);
  const glyphs = new Map();
  let flow = null;
  let hover = null;
  let linkState = runPath ? 'replay' : 'connecting';
  let pulseCount = 0;                               // number of pulses emitted (automation / tests)
  window.neuralmap = { store, scene, client, player, glyphs, get flow() { return flow; }, get pulses() { return pulseCount; } };   // debugging / automation

  const restyle = () => {
    for (const [id, g] of glyphs) {
      g.setSelected(store.selection.layer === id);
      g.setHover(hover?.layer === id);
    }
  };

  /** Push the cursor frame into every glyph, refresh alert outlines. Glyphs normalise by the store's
   *  run-wide maxima (runStats), so a replay frame renders the same whatever else is loaded or trimmed. */
  const ctx = { unitMax: 0, meanAbsMax: 0, trimmed: null };   // reused: no allocation per frame
  const applyFrame = (frame, delta) => {
    const R = store.runStats;
    ctx.trimmed = frame?.trimmed ?? null;
    for (const [id, g] of glyphs) {
      ctx.unitMax = R.unitMax.get(id) ?? 0;
      ctx.meanAbsMax = R.meanAbsMax.get(id) ?? 0;
      g.update(frame?.layers?.[id], delta, ctx);
    }
    const active = new Map();
    if (frame) for (const a of store.alerts({ window: ALERT_WINDOW })) if (a.layer) active.set(a.layer, a.kind);
    for (const [id, g] of glyphs) g.setAlert(active.get(id) ?? null);
  };

  const renderHud = (graph) => {
    if (!graph) return;
    document.title = `NeuralMap · ${graph.model_name}`;
    $('hud').innerHTML = `<div class="brand">NEURALMAP</div>
      <div class="model">${escapeHtml(graph.model_name)}</div>
      <div class="sub">${graph.nodes.length} LAYERS · ${fmtCount(graph.param_count)} PARAMS · ${escapeHtml(graph.framework)}</div>`;
  };

  let graphSig = null;
  const buildGraph = (graph) => {
    renderHud(graph);                               // text (labels, params, framework) always refreshed
    const sig = graphSignature(graph);
    if (sig === graphSig) return;                   // same structure: keep scene objects and camera
    graphSig = sig;
    scene.clearLayers();
    glyphs.clear();
    flow?.dispose();
    flow = null;
    if (!graph) return;
    const layout = computeLayout(graph);
    scene.setLayout(layout, { refit: true });      // first graph or a structural change
    for (const node of graph.nodes) {
      const g = createGlyph(node, layout.get(node.id));
      glyphs.set(node.id, g);
      scene.addLayerObject(node.id, g.group, g.pickables, (hit) => g.unitAt(hit), () => g.dispose());
    }
    flow = new SignalFlow(scene, graph, layout);
    applyFrame(store.current(), 0);
    restyle();
  };

  scene.onTick((dt, t) => {
    for (const g of glyphs.values()) g.tick(dt, t);
    flow?.tick(dt);
  });

  store.addEventListener('graph', (e) => buildGraph(e.detail));
  store.addEventListener('select', (e) => {
    restyle();
    console.info('[neuralmap] select', e.detail.layer, e.detail.unit);
  });
  scene.onHover((h) => { hover = h; restyle(); });

  // Status precedence: RECONNECTING (until the next hello) > RECOVERING FRAMES (until the gap fill
  // actually succeeds) > normal readout. Cursor/frames/hello updates never overwrite the warnings.
  let degraded = null;
  const readout = () => {
    if (!store.graph || linkState === 'reconnecting') return;
    if (degraded) {
      setStatus('LIVE · RECOVERING FRAMES', 'warn', `${degraded.error} — retrying every ≤ ${(degraded.retryIn / 1000).toFixed(0)} s`);
      return;
    }
    setReadout(store, linkState, player.playing);
  };
  player.onChange = readout;

  store.addEventListener('cursor', (e) => {
    const { frame } = e.detail;
    const pulse = shouldPulse({ ...e.detail, hasFrame: !!frame });
    // glyphs animate exactly when particles fly (one step of time); every other move snaps
    applyFrame(frame, pulse ? 1 : 0);
    if (flow && pulse) {
      flow.pulseForward(frame);
      flow.pulseBackward(frame, store.runStats);
    }
    if (pulse) pulseCount++;
    readout();
  });
  // New frames can raise the run-wide normalisers; re-render the held frame (snap) when no cursor event
  // will follow. Bulk loads / gap fills never animate.
  store.addEventListener('frames', () => { applyFrame(store.current(), 0); readout(); });
  store.addEventListener('frame', () => { if (!store.follow) applyFrame(store.current(), 0); });

  setStatus(runPath ? 'LOADING RUN…' : 'CONNECTING…', 'info', runPath ?? location.host);
  let init;
  try {
    init = await client.init();
  } catch (err) {
    console.error('[neuralmap]', err);
    const what = err instanceof HttpError ? `HTTP ${err.status} · ${err.url}` : String(err.message ?? err);
    setStatus('NO DATA', 'error', what + (runPath ? '  —  is ?run= a run directory served by this host?' : '  —  is the NeuralMap server running?'));
    return;
  }

  store.setMeta(init.meta, init.live);
  store.setRoles({ roles: init.roles, topk: init.topk });
  if (init.graph) store.setGraph(init.graph);
  else setStatus('WAITING FOR GRAPH…', 'info', 'the model has not run a forward pass yet');
  store.setFrames(init.frames);
  if (!init.live && store.frames.length) {
    // replay opens on the final state, or on ?step=N (last frame at or before N)
    let i = store.frames.length - 1;
    if (startStep !== null) {
      const after = store.frames.findIndex((f) => f.step > startStep);
      i = after === -1 ? store.frames.length - 1 : Math.max(0, after - 1);
    }
    store.setCursor(i);
  }
  readout();

  if (focusId && store.node(focusId)) store.select(focusId, null);
  if (autoplay && !init.live) player.play();

  if (init.live) {
    client.connect({
      onGraph: (g) => store.setGraph(g),
      onFrame: (f) => store.addFrame(f),          // live: store emits 'frame' {live: true} + cursor 'live'
      onFrames: (batch) => store.setFrames(batch), // gap fill: one 'frames' event, no pulses
      onRoles: (r) => store.setRoles(r),
      onStatus: (state, info) => {
        if (state === 'degraded') { degraded = info; linkState = 'live'; readout(); return; }
        if (state === 'live' && info.recovered) degraded = null;
        linkState = state;
        if (state === 'reconnecting') setStatus('RECONNECTING…', 'warn', `retry in ${(info.delay / 1000).toFixed(0)} s`);
        else readout();
      },
    });
  }
}

/** Structural identity of a graph: same nodes (id/kind/units/depth) and edges => same scene objects.
 *  Text-only fields (labels, param counts, framework) refresh the HUD without a rebuild. */
function graphSignature(g) {
  if (!g) return '';
  const n = (g.nodes ?? []).map((x) => `${x.id}|${x.kind}|${x.n_units}|${x.depth}`).join(';');
  const e = (g.edges ?? []).map((x) => `${x.src}>${x.dst}:${x.kind}`).join(';');
  return `${g.model_name}#${n}#${e}`;
}

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

main().catch((err) => {
  console.error('[neuralmap] fatal', err);
  setStatus('ERROR', 'error', String(err?.message ?? err));
});
