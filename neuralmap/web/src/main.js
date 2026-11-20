// Entry point: wire DataClient -> Store -> AtlasScene. Layer visuals here are placeholders
// (one outlined box per node); Task 11 replaces them with per-kind glyphs.

import * as THREE from 'three';
import { DataClient, HttpError } from './data.js';
import { Store } from './store.js';
import { computeLayout } from './layout.js';
import { AtlasScene, fmtCount } from './scene.js';
import { C, kindColor } from './theme.js';

const params = new URLSearchParams(location.search);
const token = params.get('token');
const runPath = params.get('run');
const focusId = params.get('select');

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
function setReadout(store, state) {
  const f = store.current();
  const mode = store.live ? (state === 'live' ? 'LIVE' : state.toUpperCase()) : 'REPLAY';
  const step = f ? `STEP ${f.step}` : 'NO FRAMES';
  statusEl.className = `status readout ${store.live && state === 'live' ? 'live' : ''}`;
  statusEl.innerHTML = '';
  for (const [k, v] of [['', mode], ['', step], ['', `${store.frames.length} FRAMES`]]) {
    const s = document.createElement('span');
    s.textContent = k + v;
    statusEl.appendChild(s);
  }
}

// ------------------------------------------------------------------------------------------------
// placeholder layer visuals
// ------------------------------------------------------------------------------------------------

const boxGeom = new THREE.BoxGeometry(1, 1, 1);
const edgeGeom = new THREE.EdgesGeometry(boxGeom);

function placeholder(node, box) {
  const accent = new THREE.Color(kindColor(node.kind));
  const base = { color: accent.clone(), opacity: node.kind === 'norm' || node.kind === 'pool' ? 0.5 : 0.85 };
  const group = new THREE.Group();
  const body = new THREE.Mesh(boxGeom, new THREE.MeshStandardMaterial({
    color: 0x06070a, emissive: accent, emissiveIntensity: 0.008, roughness: 0.8, metalness: 0.1,
    transparent: true, opacity: 0.94,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,   // keep outlines crisp on the faces
  }));
  body.scale.set(box.w, box.h, box.d);
  const edges = new THREE.LineSegments(edgeGeom, new THREE.LineBasicMaterial({
    color: accent, transparent: true, opacity: base.opacity,
  }));
  edges.scale.copy(body.scale);
  group.add(body, edges);
  group.position.set(box.x, box.y, box.z);
  return {
    group,
    pickables: [body],
    // geometries are shared across placeholders: free only this node's materials
    dispose() { body.material.dispose(); edges.material.dispose(); },
    setState({ selected = false, hover = false }) {
      edges.material.color.set(selected ? C.yellow : base.color);
      edges.material.opacity = selected || hover ? 1 : base.opacity;
      body.material.emissiveIntensity = selected ? 0.06 : hover ? 0.03 : 0.008;
      if (selected) body.material.emissive.set(C.yellow); else body.material.emissive.copy(base.color);
    },
  };
}

// ------------------------------------------------------------------------------------------------

async function main() {
  const store = new Store();
  const scene = new AtlasScene($('atlas'), store);
  const client = new DataClient({ token, runPath });
  const visuals = new Map();
  let hover = null;
  let linkState = runPath ? 'replay' : 'connecting';
  window.neuralmap = { store, scene, client };     // debugging / automation hook

  const restyle = () => {
    for (const [id, v] of visuals) v.setState({ selected: store.selection.layer === id, hover: hover?.layer === id });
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
    visuals.clear();
    if (!graph) return;
    const layout = computeLayout(graph);
    scene.setLayout(layout, { refit: true });      // first graph or a structural change
    for (const node of graph.nodes) {
      const box = layout.get(node.id);
      const v = placeholder(node, box);
      visuals.set(node.id, v);
      scene.addLayerObject(node.id, v.group, v.pickables, null, v.dispose);
    }
    restyle();
  };

  store.addEventListener('graph', (e) => buildGraph(e.detail));
  store.addEventListener('select', (e) => {
    restyle();
    console.info('[neuralmap] select', e.detail.layer, e.detail.unit);
  });
  // Status precedence: RECONNECTING (until the next hello) > RECOVERING FRAMES (until the gap fill
  // actually succeeds) > normal readout. Cursor/frames/hello updates never overwrite the warnings.
  let degraded = null;
  const readout = () => {
    if (!store.graph || linkState === 'reconnecting') return;
    if (degraded) {
      setStatus('LIVE · RECOVERING FRAMES', 'warn', `${degraded.error} — retrying every ≤ ${(degraded.retryIn / 1000).toFixed(0)} s`);
      return;
    }
    setReadout(store, linkState);
  };
  store.addEventListener('cursor', readout);
  store.addEventListener('frames', readout);      // bulk loads / gap fills (no per-frame animation)
  scene.onHover((h) => { hover = h; restyle(); });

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
  if (!init.live && store.frames.length) store.setCursor(store.frames.length - 1);   // replay opens on the final state
  readout();

  if (focusId && store.node(focusId)) store.select(focusId, null);

  if (init.live) {
    client.connect({
      onGraph: (g) => store.setGraph(g),
      onFrame: (f) => store.addFrame(f),          // live: store emits 'frame' {live: true}
      onFrames: (batch) => store.setFrames(batch), // gap fill: one 'frames' event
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
