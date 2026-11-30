// Atlas interaction helpers and UI primitives. The pure functions stay DOM-free so the expensive
// selection logic is deterministic and Node-tested before it is wired to hover cards and the pin dock.

export const NO_NEURON = 0xffffffff;

/** Parse the canonical `layer:index` form. Layer ids may themselves contain punctuation. */
export function parseNeuronSearch(text) {
  const m = /^\s*(.+):\s*(\d+)\s*$/.exec(String(text ?? ''));
  if (!m || !m[1].trim()) return null;
  const index = Number(m[2]);
  if (!Number.isSafeInteger(index)) return null;
  return { layer: m[1].trim(), index };
}

/** Find a canonical neuron row in a census frame, or -1 when it is absent. */
export function neuronRow(frame, layerId, unitIndex) {
  const li = (frame?.meta?.layers ?? []).findIndex((l) => l.id === layerId);
  if (li < 0) return -1;
  const off = frame.meta.layers[li].offset;
  if (Number.isInteger(off) && unitIndex >= 0 && unitIndex < frame.meta.layers[li].n) {
    const row = off + unitIndex;
    if (frame.layer[row] === li && frame.index[row] === unitIndex) return row;
  }
  for (let i = 0; i < frame.n; i++) if (frame.layer[i] === li && frame.index[i] === unitIndex) return i;
  return -1;
}

/** Exact neighbours in the stored 8-D response embedding. Returns [{index, distance}]. */
export function nearestNeighbors(e8, query, { k = 12, dims = 8, include = null } = {}) {
  const n = Math.floor(e8.length / dims);
  if (query < 0 || query >= n || k <= 0) return [];
  const out = [];
  const q = query * dims;
  for (let i = 0; i < n; i++) {
    if (i === query || (include && !include(i))) continue;
    let d2 = 0, valid = true;
    for (let d = 0; d < dims; d++) {
      const a = e8[q + d], b = e8[i * dims + d];
      if (!Number.isFinite(a) || !Number.isFinite(b)) { valid = false; break; }
      const x = a - b; d2 += x * x;
    }
    if (valid) out.push({ index: i, distance: Math.sqrt(d2) });
  }
  out.sort((a, b) => a.distance - b.distance || a.index - b.index);
  return out.slice(0, k);
}

/**
 * Directed wiring subgraph within `hops` of root. inId/outId are row-major (n,width), with UINT32_MAX
 * padding. An edge present in both incoming and outgoing tables is emitted once with the strongest score.
 */
export function edgeNeighborhood(root, inId, inScore, outId, outScore, { hops = 2, width = 3, n = null } = {}) {
  n ??= Math.floor(Math.min(inId.length, outId.length) / width);
  if (root < 0 || root >= n) return { nodes: [], edges: [] };
  const nodes = new Set([root]), edges = new Map();
  let frontier = new Set([root]);
  const add = (source, target, score) => {
    if (source === NO_NEURON || target === NO_NEURON || source >= n || target >= n) return;
    nodes.add(source); nodes.add(target);
    const key = `${source}>${target}`, value = Number.isFinite(score) ? score : null;
    const prev = edges.get(key);
    if (!prev || (value !== null && (prev.score === null || value > prev.score))) edges.set(key, { source, target, score: value });
  };
  for (let h = 0; h < hops && frontier.size; h++) {
    const next = new Set();
    for (const row of frontier) {
      for (let j = 0; j < width; j++) {
        const p = row * width + j, src = inId[p], dst = outId[p];
        if (src !== NO_NEURON && src < n) { add(src, row, inScore?.[p]); if (!nodes.has(src) || h + 1 < hops) next.add(src); }
        if (dst !== NO_NEURON && dst < n) { add(row, dst, outScore?.[p]); if (!nodes.has(dst) || h + 1 < hops) next.add(dst); }
      }
    }
    frontier = next;
  }
  return { nodes: [...nodes].sort((a, b) => a - b), edges: [...edges.values()].sort((a, b) => a.source - b.source || a.target - b.target) };
}

/** Sum neuron-edge scores into directed layer-to-layer bundles. */
export function aggregateBundles(group, outId, outScore, { width = 3, minScore = -Infinity } = {}) {
  const n = group.length, bundles = new Map();
  for (let source = 0; source < n; source++) {
    for (let j = 0; j < width; j++) {
      const p = source * width + j, target = outId[p], score = outScore?.[p];
      if (target === NO_NEURON || target >= n || !Number.isFinite(score) || score < minScore) continue;
      const a = group[source], b = group[target], key = `${a}>${b}`;
      const x = bundles.get(key) ?? { sourceLayer: a, targetLayer: b, sum: 0, count: 0, max: -Infinity };
      x.sum += score; x.count++; if (score > x.max) x.max = score;
      bundles.set(key, x);
    }
  }
  return [...bundles.values()].sort((a, b) => b.sum - a.sum || a.sourceLayer - b.sourceLayer || a.targetLayer - b.targetLayer);
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (v, digits = 3) => Number.isFinite(v) ? Number(v).toPrecision(digits) : 'not recorded';

function download(name, type, value) {
  const a = document.createElement('a');
  a.download = name;
  a.href = type === 'data-url' ? value : URL.createObjectURL(new Blob([value], { type }));
  a.click();
  if (type !== 'data-url') setTimeout(() => URL.revokeObjectURL(a.href), 0);
}

function sparkline(values, width = 250, height = 52) {
  const finite = values.filter((x) => Number.isFinite(x.value));
  if (!finite.length) return '<div class="au-empty">No census history</div>';
  const lo = Math.min(...finite.map((x) => x.value)), hi = Math.max(...finite.map((x) => x.value)), span = hi - lo || 1;
  const x = (i) => 3 + i * (width - 6) / Math.max(1, values.length - 1);
  let path = '';
  values.forEach((v, i) => { if (!Number.isFinite(v.value)) return; path += `${path ? 'L' : 'M'}${x(i).toFixed(1)},${(height - 4 - (v.value - lo) / span * (height - 8)).toFixed(1)}`; });
  return `<svg class="au-spark" viewBox="0 0 ${width} ${height}" aria-label="mean absolute activation over censuses"><path d="${path}"/></svg>`;
}

function wiringSvg(graph, describe, root) {
  if (!graph?.edges?.length) return '<div class="au-empty">No measured inter-layer edges for this neuron</div>';
  const edges = graph.edges.slice(0, 24), nodes = graph.nodes.filter((x) => x !== root).slice(0, 18);
  if (!nodes.length) return '<div class="au-empty">No connected neighbour neurons found</div>';
  const incoming = nodes.filter((n) => edges.some((e) => e.target === root && e.source === n));
  const outgoing = nodes.filter((n) => edges.some((e) => e.source === root && e.target === n));
  const other = nodes.filter((n) => !incoming.includes(n) && !outgoing.includes(n));
  const pos = new Map([[root, [140, 72]]]);
  const place = (xs, x) => xs.forEach((n, i) => pos.set(n, [x, 15 + i * 110 / Math.max(1, xs.length - 1)]));
  place(incoming, 24); place(outgoing, 256); place(other, 140);
  const lines = edges.map((e) => { const a = pos.get(e.source), b = pos.get(e.target); return a && b ? `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"><title>${esc(describe(e.source)?.id)} → ${esc(describe(e.target)?.id)} · ${num(e.score)}</title></line>` : ''; }).join('');
  const dots = [...pos].map(([n, p]) => `<g><circle cx="${p[0]}" cy="${p[1]}" r="${n === root ? 5 : 3}"/><title>${esc(describe(n)?.id)}</title></g>`).join('');
  return `<svg class="au-wiring" viewBox="0 0 280 145" role="img" aria-label="two-hop local wiring">${lines}${dots}</svg>`;
}

/** Mount W3 search, hover, layer isolation, pin dock, wiring and export controls. */
export function mountAtlasInteractions(root, atlas, census, store, client) {
  root.classList.add('atlas-ui');
  root.innerHTML = `<form class="au-search"><input aria-label="Find neuron" placeholder="layer:index"><button>Find</button></form>
    <div class="au-tools"><select aria-label="Isolate layer"><option value="">All layers</option></select><button data-act="shot">PNG</button><button data-act="json">JSON</button></div>
    <label class="au-bundle">Bundle threshold <input type="range" min="0" max="1" step="0.01" value="0"><span>0</span></label>
    <div class="au-hover"></div><aside class="au-dock"></aside>`;
  const q = (s) => root.querySelector(s), hover = q('.au-hover'), dock = q('.au-dock'), layers = q('select');
  const state = { row: -1, detail: null, bundles: [] };
  let worker = null, workId = 0;
  const workerJobs = new Map();
  if (typeof Worker !== 'undefined') {
    worker = new Worker(new URL('./atlasworker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => { const job = workerJobs.get(e.data.id); if (!job) return; workerJobs.delete(e.data.id); e.data.error ? job.reject(new Error(e.data.error)) : job.resolve(e.data.result); };
  }
  const neighbours = (e8, query) => {
    if (!worker) return Promise.resolve(nearestNeighbors(e8, query, { k: 12 }));
    const id = ++workId, buffer = e8.buffer.slice(e8.byteOffset, e8.byteOffset + e8.byteLength);
    return new Promise((resolve, reject) => { workerJobs.set(id, { resolve, reject }); worker.postMessage({ id, buffer, query, k: 12 }, [buffer]); });
  };

  const syncLayers = () => {
    const meta = atlas.view?.frame?.meta?.layers ?? [];
    const value = layers.value;
    layers.innerHTML = '<option value="">All layers</option>' + meta.map((l) => `<option value="${esc(l.id)}">${esc(l.id)} (${l.n.toLocaleString('en-US')})</option>`).join('');
    layers.value = meta.some((l) => l.id === value) ? value : '';
  };

  const describe = (row) => {
    const f = atlas.view?.frame;
    if (!f || row < 0 || row >= f.n) return null;
    const layer = f.meta.layers[f.layer[row]], cluster = f.cluster[row], cm = (f.meta.clusters ?? []).find((c) => c.id === cluster);
    return { row, id: `${layer?.id ?? f.layer[row]}:${f.index[row]}`, layer: layer?.id ?? String(f.layer[row]), index: f.index[row], cluster,
      stability: cm?.stability, descriptor: cm?.descriptor, meanAbs: f.metrics[4 * row], grad: f.metrics[4 * row + 1], sat: f.metrics[4 * row + 2], residual: f.metrics[4 * row + 3], flags: f.flags[row], k: f.k };
  };

  const showHover = (d, x, y) => {
    if (!d) { hover.classList.remove('on'); store.hoverCluster(null); return; }
    hover.innerHTML = `<b>${esc(d.id)}</b><span>cluster C${d.cluster}${Number.isFinite(d.stability) ? ` · stability ${num(d.stability)}` : ''}</span>
      <span>mean |a| ${num(d.meanAbs)} · ‖∇w‖₂ ${num(d.grad)}</span>${d.descriptor ? `<small>${esc(d.descriptor)}</small>` : ''}`;
    hover.style.transform = `translate(${Math.round(x + 18)}px,${Math.round(y + 18)}px)`;
    hover.classList.add('on'); store.hoverCluster(d.cluster);
  };

  const history = (id) => census.entries.map((e) => {
    const f = census.frames.get(e.k); if (!f) return { step: e.step, value: null };
    const p = parseNeuronSearch(id), row = neuronRow(f, p.layer, p.index);
    return { step: e.step, value: row < 0 ? null : f.metrics[4 * row] };
  });

  const renderDock = async (d) => {
    state.detail = d;
    if (!d) { dock.classList.remove('on'); dock.innerHTML = ''; return; }
    dock.classList.add('on');
    dock.innerHTML = `<button class="au-close" title="Close">×</button><h2>${esc(d.id)}</h2><p>cluster C${d.cluster} · census ${d.k}</p>
      ${sparkline(history(d.id))}<dl><dt>mean |a|</dt><dd>${num(d.meanAbs)}</dd><dt>‖∇w‖₂</dt><dd>${num(d.grad)}</dd><dt>alignment residual</dt><dd>${num(d.residual)}</dd></dl>
      <section class="au-extra"><div class="au-empty">Loading wiring and neighbours…</div></section>
      ${client.live && !client.isStatic ? '<button data-act="ablate">Ablate for one probe batch</button>' : ''}`;
    dock.querySelector('.au-close').onclick = () => store.selectNeuron(null);
    dock.querySelector('[data-act="ablate"]')?.addEventListener('click', async (e) => {
      e.currentTarget.disabled = true;
      try { const result = await client.neuronAction('ablate', d.id); e.currentTarget.textContent = `Δloss ${num(result.delta_loss)}`; }
      catch (err) { e.currentTarget.textContent = String(err.message ?? err); }
    });
    const f = atlas.view.frame, extra = dock.querySelector('.au-extra');
    try {
      const [top, topv, e8, inId, inS, outId, outS] = await Promise.all(['top', 'topv', 'e8', 'in_id', 'in_s', 'out_id', 'out_s'].map((n) => census.extra(f.k, n)));
      if (state.detail?.id !== d.id) return;
      const near = await neighbours(e8, d.row);
      const graph = edgeNeighborhood(d.row, inId, inS, outId, outS);
      const names = (rows) => rows.map((r) => describe(r)?.id ?? String(r));
      const edgeLines = graph.edges.slice(0, 18).map((e) => `<li>${esc(describe(e.source)?.id)} → ${esc(describe(e.target)?.id)} <span>${num(e.score)}</span></li>`).join('');
      extra.innerHTML = `<h3>Top probe inputs</h3><p class="num">${[0,1,2].map((j) => `${top[d.row * 3 + j]} (${num(topv[d.row * 3 + j])})`).join(' · ')}</p>
        <h3>Approximate co-firing neighbours <small>(8-d embedding)</small></h3><p>${names(near.map((x) => x.index)).map(esc).join(' · ')}</p>
        <h3>Local wiring <small>(2 hops · hover nodes/edges for labels)</small></h3>${wiringSvg(graph, describe, d.row)}<ul class="au-edges">${edgeLines || '<li>No stored edges</li>'}</ul>`;
      state.bundles = aggregateBundles(f.cluster, outId, outS);
      atlas.setBundles(state.bundles, Number(q('.au-bundle input').value));
      q('.au-bundle').classList.add('on');
    } catch (err) { extra.innerHTML = `<div class="au-empty">Wiring details unavailable: ${esc(err.message ?? err)}</div>`; }
  };

  atlas.on('hover', (x) => { const d = describe(x.neuron); showHover(d, x.x, x.y); });
  atlas.on('view', () => { syncLayers(); if (state.detail) renderDock(describe(neuronRow(atlas.view.frame, ...Object.values(parseNeuronSearch(state.detail.id))))); });
  store.addEventListener('select-neuron', (e) => {
    const p = parseNeuronSearch(e.detail.id), row = p && atlas.view ? neuronRow(atlas.view.frame, p.layer, p.index) : -1;
    state.row = row; renderDock(describe(row));
  });
  q('.au-search').addEventListener('submit', (e) => {
    e.preventDefault(); const p = parseNeuronSearch(e.currentTarget.elements[0].value);
    if (!p || !atlas.view || neuronRow(atlas.view.frame, p.layer, p.index) < 0) { e.currentTarget.classList.add('bad'); return; }
    e.currentTarget.classList.remove('bad'); store.selectNeuron(`${p.layer}:${p.index}`);
  });
  layers.addEventListener('change', () => { atlas.setLayerFilter(layers.value ? [layers.value] : null); });
  q('[data-act="shot"]').onclick = () => download(`neuralmap-atlas-census-${atlas.info()?.k}.png`, 'data-url', atlas.canvas.toDataURL('image/png'));
  q('[data-act="json"]').onclick = () => download(`neuralmap-${state.detail?.id?.replace(/[:]/g, '-') ?? 'atlas'}.json`, 'application/json', JSON.stringify(state.detail ?? atlas.info(), null, 2));
  q('.au-bundle input').addEventListener('input', (e) => {
    q('.au-bundle span').textContent = e.target.value;
    atlas.setBundles(state.bundles, Number(e.target.value));
  });
  syncLayers();
  return { renderDock, dispose() { worker?.terminate(); root.innerHTML = ''; } };
}

