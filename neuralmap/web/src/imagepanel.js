// Pure image-to-neuron geometry plus the W4 panel renderer.
import { viridis } from './theme.js';

/** Rows whose any top-3 support box covers input pixel (x,y), weighted by probe mean |a|. */
export function supportCover(box, metrics, x, y, { n = Math.floor(box.length / 12), minWeight = 0 } = {}) {
  const out = [];
  for (let i = 0; i < n; i++) {
    let hit = false;
    for (let j = 0; j < 3; j++) {
      const p = i * 12 + j * 4, y0 = box[p], x0 = box[p + 1], y1 = box[p + 2], x1 = box[p + 3];
      if (y1 > y0 && x1 > x0 && y >= y0 && y < y1 && x >= x0 && x < x1) { hit = true; break; }
    }
    const weight = metrics[4 * i];
    if (hit && Number.isFinite(weight) && weight >= minWeight) out.push({ index: i, weight });
  }
  return out.sort((a, b) => b.weight - a.weight || a.index - b.index);
}

/** Source rectangle of sample `index` in the saved probe sheet. */
export function sheetCrop(sheet, index) {
  if (!sheet || index < 0 || index >= sheet.count) return null;
  const col = index % sheet.cols, row = Math.floor(index / sheet.cols);
  return { x: col * sheet.tile_w, y: row * sheet.tile_h, width: sheet.tile_w, height: sheet.tile_h };
}

/** Position an annotation pin by its canonical neuron id. */
export function annotationRow(annotation, frame) {
  const id = annotation?.target?.neuron; if (!id) return -1;
  const m = /^(.*):(\d+)$/.exec(id); if (!m) return -1;
  const li = (frame.meta?.layers ?? []).findIndex((l) => l.id === m[1]), unit = Number(m[2]);
  if (li < 0) return -1;
  for (let i = 0; i < frame.n; i++) if (frame.layer[i] === li && frame.index[i] === unit) return i;
  return -1;
}

const b64bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

export async function mountImagePanel(root, atlas, census, store, client) {
  const probe = await client.probeMeta().catch(() => null);
  let layer = '', frame = null, box = null;
  root.classList.add('image-panel');
  root.innerHTML = `<header><b>Image → neurons</b><button type="button" class="ip-toggle">Hide</button></header>
    <div class="ip-body"><canvas class="ip-signal" aria-label="input signal plot"></canvas><div class="ip-stage"><img alt="current training input"><canvas></canvas></div>
    <select aria-label="Activation heat layer"></select><p class="ip-legend">Patch highlighting combines receptive-field geometry with probe census mean |a|; it is not the current image's per-neuron response.</p>
    <div class="ip-patches"></div></div>`;
  const img = root.querySelector('img'), canvas = root.querySelector('.ip-stage canvas'), signal = root.querySelector('.ip-signal'), select = root.querySelector('select'), patches = root.querySelector('.ip-patches');
  root.querySelector('.ip-toggle').onclick = () => root.classList.toggle('collapsed');

  const drawHeat = () => {
    const heat = frame?.live_image?.heat?.[layer], ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height); if (!heat) return;
    const data = b64bytes(heat), off = document.createElement('canvas'); off.width = off.height = 16;
    const oc = off.getContext('2d'), px = oc.createImageData(16, 16);
    for (let i = 0; i < 256; i++) { const c = viridis(data[i] / 255); px.data.set([c[0], c[1], c[2], Math.round(185 * data[i] / 255)], 4 * i); }
    oc.putImageData(px, 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  };
  const setFrame = (f) => {
    frame = f; const live = f?.live_image;
    if (!live) return;
    root.classList.add('on');
    const titleEl = root.querySelector('header b');
    const modality = (live.modality || 'input').toUpperCase();
    if (titleEl) titleEl.textContent = `${modality} → neurons`;

    let tokenEl = root.querySelector('.ip-token-repr');
    if (Array.isArray(live.tokens)) {
      if (!tokenEl) {
        tokenEl = document.createElement('div'); tokenEl.className = 'ip-token-repr';
        root.querySelector('.ip-stage').before(tokenEl);
      }
      tokenEl.textContent = `tokens  ${live.tokens.join(' ')}`;
    } else tokenEl?.remove();

    const values = live.waveform ?? live.values;
    signal.style.display = Array.isArray(values) && values.length ? 'block' : 'none';
    if (signal.style.display === 'block') {
      const rect = signal.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
      signal.width = Math.max(1, Math.round(rect.width * dpr)); signal.height = Math.round(62 * dpr);
      const g = signal.getContext('2d'), w = signal.width, h = signal.height;
      g.clearRect(0, 0, w, h); g.strokeStyle = getComputedStyle(root).getPropertyValue('--grid');
      g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
      const lo = Math.min(...values), hi = Math.max(...values), span = Math.max(hi - lo, 1e-9);
      g.strokeStyle = getComputedStyle(root).getPropertyValue('--accent'); g.lineWidth = dpr;
      g.beginPath(); values.forEach((v, i) => { const x = i * w / Math.max(1, values.length - 1), y = h - (v - lo) / span * h; i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke();
      signal.title = live.waveform ? 'Downsampled waveform' : 'Feature intensity profile';
    }

    if (live.png_b64) {
      root.querySelector('.ip-text-repr')?.remove();
      img.style.display = 'block'; canvas.style.display = 'block';
      img.src = `data:image/png;base64,${live.png_b64}`;
      const names = Object.keys(live.heat ?? {}); if (!names.includes(layer)) layer = names[0] ?? '';
      select.innerHTML = names.map((n) => `<option>${n}</option>`).join(''); select.value = layer;
      img.onload = () => { canvas.width = img.clientWidth; canvas.height = img.clientHeight; drawHeat(); };
      drawHeat();
    } else if (live.text) {
      img.style.display = 'none'; canvas.style.display = 'none';
      let textEl = root.querySelector('.ip-text-repr');
      if (!textEl) {
        textEl = document.createElement('pre');
        textEl.className = 'ip-text-repr';
        textEl.style.cssText = 'max-height:160px;overflow:auto;font-size:11px;padding:6px;background:var(--tint);border-left:2px solid var(--accent);white-space:pre-wrap;';
        root.querySelector('.ip-stage').appendChild(textEl);
      }
      textEl.textContent = live.text;
    }
  };
  select.onchange = () => { layer = select.value; drawHeat(); };
  canvas.onpointermove = async (e) => {
    const f = atlas.view?.frame; if (!f || !probe?.sheet) return;
    box ??= await census.extra(f.k, 'box').catch(() => null); if (!box) return;
    const r = canvas.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * probe.sheet.tile_w, y = (e.clientY - r.top) / r.height * probe.sheet.tile_h;
    atlas.setHighlights(supportCover(box, f.metrics, x, y).slice(0, 500).map((v) => v.index));
  };
  canvas.onpointerleave = () => atlas.setHighlights([]);
  atlas.on('hover', async (d) => {
    const f = atlas.view?.frame; if (!f || d.neuron < 0 || probe?.input_kind !== 'image') { patches.innerHTML = ''; return; }
    const top = await census.extra(f.k, 'top').catch(() => null); if (!top) return;
    patches.innerHTML = '<b>Top probe patches</b><div>' + [0,1,2].map((j) => {
      const id = top[d.neuron * 3 + j], crop = sheetCrop(probe.sheet, id); if (!crop) return '';
      const url = client.probeUrl('sheet.png');
      return `<span title="probe ${id}" style="width:${crop.width}px;height:${crop.height}px;background-image:url('${url}');background-position:-${crop.x}px -${crop.y}px"></span>`;
    }).join('') + '</div>';
  });
  store.addEventListener('cursor', (e) => setFrame(e.detail.frame));
  setFrame(store.current());
  if (probe?.input_kind === 'text') {
    const text = await client.probeText(); root.classList.add('on');
    root.querySelector('.ip-body').innerHTML = `<p class="ip-legend">Text probe windows</p><pre>${JSON.stringify(text?.samples ?? [], null, 2)}</pre>`;
  }
  return { setFrame };
}

