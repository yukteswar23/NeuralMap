// Entry point: wire DataClient -> Store -> AtlasScene, build one glyph per layer plus the signal flow,
// drive them from the store's cursor, and mount the HUD (top-left), timeline (bottom) and inspector (right).
// Theme: light by default, ?theme= or the remembered choice; the HUD button or the T key toggles it.
// The vendored fonts are loaded before anything draws text to a canvas.
// Views (top tabs): "Neuron atlas" (census point cloud, atlas.js) when the run has a census, else only
// "Architecture" (the tower). ?view=atlas|arch picks the first view. The hidden view's render loop is paused.

import { DataClient, HttpError } from './data.js';
import { Store } from './store.js';
import { computeLayout } from './layout.js';
import { AtlasScene } from './scene.js';
import { createGlyph } from './glyphs.js';
import { SignalFlow } from './flow.js';
import { shouldPulse } from './pulse.js';
import { Hud } from './hud.js';
import { Timeline, keyAction } from './timeline.js';
import { Inspector } from './inspector.js';
import { applyTheme, initialTheme, nextTheme, themeEvents, tokens } from './theme.js';
import { CensusStore } from './census.js';
import { Atlas, mountAtlasPanel } from './atlas.js';
import { mountAtlasInteractions, neuronRow } from './atlasui.js';
import { mountImagePanel } from './imagepanel.js';
import { mountAskPanel } from './askpanel.js';

const params = new URLSearchParams(location.search);
const token = params.get('token');
const runPath = params.get('run');
const focusId = params.get('select');
const startStep = params.has('step') ? Number(params.get('step')) : null;
const autoplay = params.get('play') === '1';
const startView = params.get('view');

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

// Once data flows the HUD carries mode / step / frames; the centre status line is only for
// loading, warnings and errors.
const hideStatus = () => { if (statusEl.className !== 'status hidden') { statusEl.className = 'status hidden'; statusEl.innerHTML = ''; } };

/** Wait (bounded) for the vendored faces canvas text uses: Instrument Sans (UI) and KaTeX (maths). */
async function loadFonts(timeoutMs = 3000) {
  if (!document.fonts?.load) return;
  const faces = ['400 13px "Instrument Sans"', '500 13px "Instrument Sans"', '600 13px "Instrument Sans"',
    '400 12px KaTeX_Main', 'italic 400 12px KaTeX_Math'];
  await Promise.race([
    Promise.all(faces.map((f) => document.fonts.load(f).catch(() => null))),
    new Promise((r) => setTimeout(r, timeoutMs)),
  ]);
}

// ------------------------------------------------------------------------------------------------

async function main() {
  applyTheme(initialTheme());
  await loadFonts();
  const store = new Store();
  const scene = new AtlasScene($('atlas'), store);
  const client = new DataClient({ token, runPath });
  const hud = new Hud($('hud'), store);
  const timeline = new Timeline($('timeline'), store);
  const inspector = new Inspector($('inspector'), store);
  const player = timeline.player;
  const glyphs = new Map();
  let flow = null;
  let hover = null;
  let linkState = runPath ? 'replay' : 'connecting';
  let pulseCount = 0;                               // number of pulses emitted (automation / tests)
  const census = new CensusStore(client.censusSource());
  let atlas = null;
  let auxiliaryPanels = false;
  let view = 'arch';
  window.neuralmap = { store, scene, client, player, glyphs, hud, timeline, inspector, applyTheme, census, get flow() { return flow; }, get pulses() { return pulseCount; }, get atlas() { return atlas; }, get view() { return view; } };   // debugging / automation

  // views -------------------------------------------------------------------------------------------
  const setView = (v) => {
    view = v === 'atlas' && atlas ? 'atlas' : 'arch';
    document.body.classList.toggle('view-atlas', view === 'atlas');
    for (const b of document.querySelectorAll('#tabs [data-view]')) b.setAttribute('aria-selected', String(b.dataset.view === view));
    scene.setActive(view === 'arch');
    atlas?.setActive(view === 'atlas');
  };
  window.neuralmap.setView = setView;
  $('tabs').addEventListener('click', (e) => { const b = e.target.closest('[data-view]'); if (b) setView(b.dataset.view); });
  $('open-simulation').addEventListener('click', () => {
    const url = new URL('./simulation.html', location.href);
    for (const key of ['token', 'run', 'theme']) if (params.has(key)) url.searchParams.set(key, params.get(key));
    const step = store.current()?.step;
    if (Number.isFinite(step)) url.searchParams.set('step', String(step));
    window.open(url, '_blank', 'popup=yes,width=1440,height=900,noopener');
  });
  /** Training step the atlas shows: the timeline cursor, else the newest census. */
  const atlasStep = () => store.current()?.step ?? census.latest?.step ?? 0;

  /** (Re)read the census index; on the first census build the atlas. Load the newest census first (it is
   *  what opens), then the older ones in the background for scrubbing. Never blocks the tower. */
  let censusRun = null;
  const startCensus = async () => {
    const t0 = performance.now();
    let entries;
    try { entries = await census.loadIndex(); } catch (err) { console.warn('[neuralmap] census index unavailable', err); return; }
    if (!entries.length) return;
    const first = !atlas;
    if (first) {
      atlas = new Atlas($('neurons'), census, tokens());
      mountAtlasPanel($('atlas-panel'), $('atlas-info'), atlas);
      mountAtlasInteractions($('atlas-ui'), atlas, census, store, client);
      if (!auxiliaryPanels) {
        auxiliaryPanels = true;
        mountImagePanel($('image-panel'), atlas, census, store, client).catch((err) => console.warn('[neuralmap] image panel', err));
        mountAskPanel($('ask-panel'), atlas, store, client).catch((err) => console.warn('[neuralmap] Ask panel', err));
      }
      atlas.on('select', (d) => {
        store.selectNeuron(d.neuron >= 0 ? `${d.layer}:${d.index}` : null);
        console.info('[neuralmap] neuron', d.neuron >= 0 ? `${d.layer}:${d.index}` : 'none');
      });
      document.body.classList.add('has-census');
      setView(startView === 'arch' ? 'arch' : 'atlas');
    }
    await census.load(census.latest.k);
    atlas.setStep(atlasStep());
    if (first) {
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));   // drawn
      window.neuralmap.censusLoadMs = performance.now() - t0;
    }
    if (censusRun) return;
    censusRun = (async () => {
      for (const e of [...census.entries].reverse()) {
        try { await census.load(e.k); } catch (err) { console.warn('[neuralmap] census', e.k, err); }
      }
      censusRun = null;
    })();
  };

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
    if (graph) document.title = `NeuralMap · ${graph.model_name}`;
  };

  let graphSig = null;
  let layout = null;
  /** (Re)create glyphs and the signal flow for the current layout; materials bake the theme palette. */
  const buildObjects = (graph) => {
    scene.clearLayers();
    glyphs.clear();
    flow?.dispose();
    flow = null;
    if (!graph || !layout) return;
    const index = new Map(layout.order.map((id, i) => [id, i]));
    for (const node of graph.nodes) {
      const g = createGlyph(node, layout.get(node.id), { index: index.get(node.id) ?? 0 });
      glyphs.set(node.id, g);
      scene.addLayerObject(node.id, g.group, g.pickables, (hit) => g.unitAt(hit), () => g.dispose());
    }
    flow = new SignalFlow(scene, graph, layout);
    applyFrame(store.current(), 0);
    restyle();
  };
  const buildGraph = (graph) => {
    renderHud(graph);                               // text (labels, params, framework) always refreshed
    const sig = graphSignature(graph);
    if (sig === graphSig) return;                   // same structure: keep scene objects and camera
    graphSig = sig;
    layout = graph ? computeLayout(graph) : null;
    if (layout) scene.setLayout(layout, { refit: true });   // first graph or a structural change
    buildObjects(graph);
  };

  // theme: stage + glyphs + flow are rebuilt (camera, selection and cursor kept); panels redraw themselves
  themeEvents.addEventListener('theme', () => {
    scene.setTheme();
    buildObjects(store.graph);
  });
  const toggleTheme = () => applyTheme(nextTheme());
  hud.onThemeToggle(toggleTheme);
  window.addEventListener('keydown', (e) => { if (keyAction(e)?.type === 'theme') { e.preventDefault(); toggleTheme(); } });

  scene.onTick((dt, t) => {
    for (const g of glyphs.values()) g.tick(dt, t);
    flow?.tick(dt);
  });

  store.addEventListener('graph', (e) => buildGraph(e.detail));
  store.addEventListener('select', (e) => {
    restyle();
    if (atlas) {
      const { layer, unit } = e.detail;
      atlas.setLayerFilter(layer ? [layer] : null);
      atlas.setSelected(layer && Number.isInteger(unit) && atlas.view ? neuronRow(atlas.view.frame, layer, unit) : -1);
    }
    console.info('[neuralmap] select', e.detail.layer, e.detail.unit);
  });
  scene.onHover((h) => { hover = h; restyle(); });

  // Status precedence: RECONNECTING (until the next hello) > RECOVERING FRAMES (until the gap fill
  // actually succeeds) > normal readout. Cursor/frames/hello updates never overwrite the warnings.
  let degraded = null;
  const readout = () => {
    hud.setLink(degraded ? 'degraded' : linkState);
    hud.setPlaying(player.playing);
    if (!store.graph || linkState === 'reconnecting') return;
    if (degraded) {
      setStatus('Live · recovering frames', 'warn', `${degraded.error} — retrying every ≤ ${(degraded.retryIn / 1000).toFixed(0)} s`);
      return;
    }
    hideStatus();
  };
  timeline.onChange(readout);

  store.addEventListener('cursor', (e) => {
    const { frame } = e.detail;
    if (atlas && frame) atlas.setStep(frame.step);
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

  setStatus(runPath ? 'Loading run…' : 'Connecting…', 'info', runPath ?? location.host);
  let init;
  try {
    init = await client.init();
  } catch (err) {
    console.error('[neuralmap]', err);
    const what = err instanceof HttpError ? `HTTP ${err.status} · ${err.url}` : String(err.message ?? err);
    setStatus('No data', 'error', what + (runPath ? '  —  is ?run= a run directory served by this host?' : '  —  is the NeuralMap server running?'));
    return;
  }

  store.setMeta(init.meta, init.live);
  if (!init.live) linkState = 'replay';           // a recorded run served by `neuralmap serve` (no ?run=)
  store.setRoles({ roles: init.roles, topk: init.topk });
  if (init.graph) store.setGraph(init.graph);
  else setStatus('Waiting for graph…', 'info', 'the model has not run a forward pass yet');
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

  startCensus();
  if (focusId && store.node(focusId)) store.select(focusId, null);
  if (autoplay && !init.live) player.play();

  if (init.live) {
    client.connect({
      onGraph: (g) => store.setGraph(g),
      onFrame: (f) => store.addFrame(f),          // live: store emits 'frame' {live: true} + cursor 'live'
      onFrames: (batch) => store.setFrames(batch), // gap fill: one 'frames' event, no pulses
      onRoles: (r) => store.setRoles(r),
      onCensus: () => startCensus(),
      onStatus: (state, info) => {
        if (state === 'degraded') { degraded = info; linkState = 'live'; readout(); return; }
        if (state === 'live' && info.recovered) degraded = null;
        linkState = state;
        if (state === 'reconnecting') { hud.setLink('reconnecting'); setStatus('Reconnecting…', 'warn', `retry in ${(info.delay / 1000).toFixed(0)} s`); }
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

main().catch((err) => {
  console.error('[neuralmap] fatal', err);
  setStatus('Error', 'error', String(err?.message ?? err));
});
