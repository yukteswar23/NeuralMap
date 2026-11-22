// Dedicated retro signal laboratory window. It reuses the scientific architecture glyphs and measured
// frames, but runs a continuous, non-mutating carrier simulation with its own telemetry and transport.

import { DataClient } from './data.js';
import { Store } from './store.js';
import { computeLayout } from './layout.js';
import { AtlasScene } from './scene.js';
import { createGlyph } from './glyphs.js';
import { SignalFlow } from './flow.js';
import { SignalSimulator, scenarioFrame, summarizeSignalFrame } from './simulation.js';
import { InputDeck } from './inputdeck.js';
import { Timeline, keyAction } from './timeline.js';
import { applyTheme, initialTheme, nextTheme, themeEvents } from './theme.js';

const params = new URLSearchParams(location.search);
const store = new Store();
applyTheme(params.has('theme') ? initialTheme() : 'dark');
const client = new DataClient({ token: params.get('token'), runPath: params.get('run') });
const scene = new AtlasScene(document.getElementById('atlas'), store);
const timeline = new Timeline(document.getElementById('timeline'), store);
const status = document.getElementById('sim-status');
const glyphs = new Map();
let layout = null, flow = null, inputDeck = null;

const simulator = new SignalSimulator(document.getElementById('signal-lab'), store, () => flow,
  () => inputDeck?.pulse(), ({ frame }) => applyFrame(frame, 1));
window.neuralmap = { store, scene, client, timeline, simulator, glyphs, get flow() { return flow; }, get inputDeck() { return inputDeck; } };

const applyFrame = (frame, delta = 0) => {
  const R = store.runStats;
  for (const [id, glyph] of glyphs) glyph.update(frame?.layers?.[id], delta, {
    unitMax: R.unitMax.get(id) ?? 0, meanAbsMax: R.meanAbsMax.get(id) ?? 0, trimmed: frame?.trimmed ?? null,
  });
};

const build = (graph) => {
  scene.clearLayers(); glyphs.clear(); flow?.dispose(); inputDeck?.dispose(); flow = null; inputDeck = null;
  if (!graph) return;
  layout = computeLayout(graph);
  scene.setLayout(layout, { refit: true });
  const order = new Map(layout.order.map((id, i) => [id, i]));
  for (const node of graph.nodes) {
    const glyph = createGlyph(node, layout.get(node.id), { index: order.get(node.id) ?? 0 });
    glyphs.set(node.id, glyph);
    scene.addLayerObject(node.id, glyph.group, glyph.pickables, (hit) => glyph.unitAt(hit), () => glyph.dispose());
  }
  flow = new SignalFlow(scene, graph, layout);
  flow.setScenario(simulator.scenario);
  inputDeck = new InputDeck(scene, layout, client);
  applyFrame(scenarioFrame(store.current(), store.graph, simulator.scenario));
};

store.addEventListener('graph', (e) => build(e.detail));
store.addEventListener('cursor', (e) => applyFrame(scenarioFrame(e.detail.frame, store.graph, simulator.scenario), 1));
store.addEventListener('frames', () => applyFrame(scenarioFrame(store.current(), store.graph, simulator.scenario)));
scene.onTick((dt, t) => {
  for (const glyph of glyphs.values()) glyph.tick(dt, t);
  flow?.tick(dt);
  inputDeck?.tick(dt);
  simulator.tick(dt);
});
themeEvents.addEventListener('theme', () => { scene.setTheme(); build(store.graph); });
window.addEventListener('keydown', (e) => {
  const tag = e.target?.tagName ?? '';
  if ((e.key === 's' || e.key === 'S') && !/^(INPUT|TEXTAREA|SELECT)$/.test(tag)) { e.preventDefault(); simulator.toggle(); return; }
  const action = keyAction(e);
  if (action?.type === 'theme') { e.preventDefault(); applyTheme(nextTheme()); }
  else if (action?.type === 'escape') window.close();
});

async function start() {
  try {
    const init = await client.init();
    store.setMeta(init.meta, init.live);
    store.setRoles({ roles: init.roles, topk: init.topk });
    if (init.graph) store.setGraph(init.graph);
    store.setFrames(init.frames);
    if (!init.live && store.frames.length) {
      const wanted = Number(params.get('step'));
      let index = store.frames.length - 1;
      if (Number.isFinite(wanted)) {
        const after = store.frames.findIndex((f) => f.step > wanted);
        index = after < 0 ? store.frames.length - 1 : Math.max(0, after - 1);
      }
      store.setCursor(index);
    }
    const strongest = summarizeSignalFrame(store.current(), store.graph).strongestLayer;
    if (strongest) store.select(strongest, null);       // opens the dedicated magnified engineering inset
    status.textContent = init.live ? 'Live carrier field' : 'Recorded carrier field';
    status.className = 'ready';
    simulator.setRunning(true);
    if (init.live) client.connect({
      onGraph: (g) => store.setGraph(g), onFrame: (f) => store.addFrame(f), onFrames: (fs) => store.setFrames(fs),
      onRoles: (r) => store.setRoles(r), onStatus: (state) => { status.textContent = state === 'live' ? 'Live carrier field' : state; },
    });
  } catch (error) {
    console.error('[neuralmap signal lab]', error);
    status.textContent = `Unavailable · ${error.message ?? error}`;
    status.className = 'error';
  }
}

start();
