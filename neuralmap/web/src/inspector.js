// Right-hand scientific inspector for the selected layer (hidden until a selection exists).
// Sections: header (id, kind, label, shapes, params, units), ROLE (+ MEASURED / HYPOTHESIS badge, per-head
// roles for attention), ALERTS for the layer, activation histogram over time (heatmap) + current
// histogram, dead / saturated fraction, gradient norm (log), update ratio (log, typical band), conv
// feature maps or attention heads (pattern tiles, entropy bars, entropy vs step), the sampled units at
// the cursor (click to select one) and the unit view (activation vs step + top-activating inputs).
//
// Redraw policy: nothing is drawn per animation frame. Store events mark parts dirty ('data' when frames
// arrive or the selection changes, 'cursor' when the cursor moves, 'roles' when roles/top-k change) and
// one requestAnimationFrame flushes them. Time charts draw their data once and move only a cheap cursor
// overlay canvas afterwards. A theme change rebuilds the open inspector (scroll position kept). Section
// titles and axis labels carry inline maths ($...$): KaTeX in the DOM, Computer Modern on canvas.

import { lineChart, heatmap, histogram, patternTile, cursorOverlay, prepCanvas, niceTicks, fmtTick,
  fmtNum, rampCss, STYLE, texHtml, drawMath } from './charts.js';
import { themeEvents, layerColor } from './theme.js';
import { computeLayout } from './layout.js';
import { toPoints, valueAt, histMatrix, unitIndex, roleBadge, sampleKind, recentAlerts, hasStats,
  fmtShape, escapeHtml, dedupTopk } from './series.js';
import { keyAction } from './timeline.js';
import { alertName } from './hud.js';
import { FULL_PAYLOAD_FRAMES, UNIT_ACT_FRAMES } from './store.js';

const ALERT_WINDOW = 5;                       // same "active" window as the 3D alert outlines
const UPDATE_BAND = [1e-4, 1e-2];             // typical ‖ΔW‖/‖W‖ per step
const headColor = (h) => STYLE.series[h % STYLE.series.length];      // categorical, cycled

const fmtCount = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n ?? 0));
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };

function section(title, cls = '') {
  const s = el('section', `ins-sec ${cls}`);
  s.innerHTML = `<h3><span class="t">${texHtml(title)}</span><span class="ro"></span></h3>`;
  return { root: s, ro: s.querySelector('.ro') };
}

/** A chart with a data canvas and a cursor-overlay canvas stacked on top. */
function chartBox(height, caption) {
  const box = el('div', 'chart');
  box.style.height = `${height}px`;
  const base = el('canvas', 'base');
  const ov = el('canvas', 'ov');
  box.append(base, ov);
  const frag = [box];
  if (caption) frag.push(el('p', 'cap', caption));
  return { box, base, ov, nodes: frag };
}

export class Inspector {
  constructor(root, store) {
    this.el = root;
    this.store = store;
    this.layer = null;
    this.parts = [];
    this._raf = 0;
    this._dirty = { data: false, cursor: false, roles: false };
    root.classList.add('inspector');
    root.setAttribute('aria-hidden', 'true');
    root.innerHTML = '<header class="ins-head"></header><div class="ins-body"></div>';
    this.$head = root.querySelector('.ins-head');
    this.$body = root.querySelector('.ins-body');
    this.$head.addEventListener('click', (e) => { if (e.target.closest('.close')) store.select(null, null); });

    store.addEventListener('select', (e) => this._onSelect(e.detail));
    store.addEventListener('graph', () => { if (this.layer) this._build(); });
    const data = () => this._mark('data');
    store.addEventListener('frames', data);
    store.addEventListener('frame', data);
    store.addEventListener('cursor', () => this._mark('cursor'));
    store.addEventListener('roles', () => this._mark('roles'));
    themeEvents.addEventListener('theme', () => {
      if (!this.layer) return;
      const top = this.$body.scrollTop;
      this._build();
      this.$body.scrollTop = top;
    });
    window.addEventListener('resize', () => this._mark('data'));
    window.addEventListener('keydown', (e) => {
      if (keyAction(e)?.type === 'escape' && store.selection.layer) { e.preventDefault(); store.select(null, null); }
    });
  }

  get open() { return !!this.layer; }

  _mark(kind) {
    if (!this.layer) return;
    this._dirty[kind] = true;
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => this._flush());
  }

  _flush() {
    this._raf = 0;
    const d = this._dirty;
    this._dirty = { data: false, cursor: false, roles: false };
    if (!this.layer) return;
    const s = this.store;
    this.xDomain = s.frames.length ? [s.frames[0].step, s.frames[s.frames.length - 1].step] : null;
    const frame = s.current();
    const fresh = this._freshUnit;              // a unit was (re)selected: draw only its new parts
    this._freshUnit = false;
    for (const p of this.parts) {
      try {
        const newUnit = fresh && p.unitPart;
        if ((d.data || newUnit) && p.data) p.data();
        if ((d.roles || newUnit) && p.roles) p.roles();
        if ((d.data || d.cursor || d.roles || newUnit) && p.cursor) p.cursor(frame);
      } catch (err) {
        console.error('[neuralmap] inspector', p.name, err);
      }
    }
  }

  _onSelect({ layer, unit }) {
    const open = !!layer && !!this.store.node(layer);
    document.body.classList.toggle('inspecting', open);
    this.el.setAttribute('aria-hidden', open ? 'false' : 'true');
    if (!open) {
      this.layer = null;
      this.parts = [];
      this.$head.innerHTML = '';
      this.$body.innerHTML = '';
      return;
    }
    if (layer !== this.layer) {
      this.layer = layer;
      this._build();
    } else {
      this._buildUnit();                        // only the unit changed: keep the layer charts
      this._mark('cursor');
    }
    if (unit !== null && unit !== undefined) {
      requestAnimationFrame(() => this.$unit?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
    }
  }

  // ----------------------------------------------------------------------------------------------
  // building
  // ----------------------------------------------------------------------------------------------

  _build() {
    const s = this.store;
    const node = s.node(this.layer);
    if (!node) { s.select(null, null); return; }
    this.node = node;
    this.parts = [];
    this.$unitHost = null;                      // never build a unit view into a previous layer's host
    this.$unit = null;
    this.$body.innerHTML = '';
    this.$body.scrollTop = 0;
    this._header(node);

    const unsupported = !!node.meta?.unsupported;
    const recorded = hasStats(s.frames, node.id);
    this._role();
    this._alerts();
    if (unsupported || !recorded) {
      const sec = section('No statistics', 'notice');
      sec.root.append(el('p', 'msg', unsupported
        ? `<b>Not recorded</b> — the recorder does not support <code>${escapeHtml(node.meta?.class ?? node.kind)}</code> layers, so no activation, gradient or update statistics were captured.`
        : (s.frames.length ? '<b>No data</b> — no recorded frame contains statistics for this layer.' : '<b>Waiting</b> — no frames recorded yet.')));
      this.$body.append(sec.root);
      if (!unsupported) {
        // live run: rebuild as soon as a frame carries statistics for this layer
        this.parts.push({ name: 'wait', data: () => { if (hasStats(s.frames, node.id)) this._build(); } });
      }
      this._mark('data'); this._mark('roles');
      return;
    }
    this._activations();
    this._deadSat();
    this._grad();
    this._update();
    if (node.kind === 'conv') this._featureMaps();
    if (node.kind === 'attention') this._heads();
    this._units();
    this.$unitHost = el('div', 'unit-host');
    this.$body.append(this.$unitHost);
    this._buildUnit();
    this._mark('data'); this._mark('roles');
  }

  _header(node) {
    const sampled = node.sampled_units?.length ?? 0;
    const kind = node.kind ?? 'other';
    const unitWord = kind === 'attention' ? 'Heads' : kind === 'conv' ? 'Channels' : 'Units';
    const order = computeLayout(this.store.graph).order.indexOf(node.id);
    const lc = layerColor(Math.max(0, order)).color;          // same categorical colour as the 3-D slab
    this.$head.innerHTML = `
      <div class="h-top">
        <span class="kind" style="--layer-col:${lc}"><i></i>${escapeHtml(kind)}</span>
        <span class="h-depth">depth ${escapeHtml(String(node.depth ?? 0))}</span>
        <button class="close" type="button" title="close (Esc)">Esc&nbsp;✕</button>
      </div>
      <div class="h-id">${escapeHtml(node.id)}</div>
      <div class="h-label">${escapeHtml(node.label ?? '')}${node.meta?.class ? ` <span class="dim">· ${escapeHtml(node.meta.class)}</span>` : ''}</div>
      <dl class="h-kv">
        <dt>In</dt><dd>${escapeHtml(fmtShape(node.in_shape))}</dd>
        <dt>Out</dt><dd>${escapeHtml(fmtShape(node.out_shape))}</dd>
        <dt>Params</dt><dd>${node.params ? escapeHtml(fmtCount(node.params)) : '0 <span class="dim">(parameter-free)</span>'}</dd>
        <dt>${unitWord}</dt><dd>${escapeHtml(sampled)} <span class="dim">sampled /</span> ${escapeHtml(node.n_units ?? '—')}</dd>
      </dl>`;
  }

  _role() {
    const sec = section('Role');
    const body = el('div', 'role');
    sec.root.append(body);
    this.$body.append(sec.root);
    this.parts.push({
      name: 'role',
      roles: () => {
        const r = this.store.roles?.[this.layer];
        const b = roleBadge(r);
        if (!b) { body.innerHTML = '<p class="msg">No role assigned yet — roles are computed from the recorded statistics as training runs.</p>'; return; }
        const heads = Array.isArray(r.heads) ? r.heads : [];
        body.innerHTML = `
          <div class="role-line">${b.badge ? `<span class="badge ${b.badge === 'HYPOTHESIS' ? 'hyp' : 'meas'}">${escapeHtml(b.badge)}</span>` : ''}<span class="role-name">${escapeHtml(r.role)}</span></div>
          ${r.evidence ? `<p class="evidence"><span class="dim">Evidence</span> ${escapeHtml(r.evidence)}</p>` : ''}
          ${b.note ? `<div class="role-line sub"><span class="badge hyp">HYPOTHESIS</span><span class="note">${escapeHtml(b.note)}</span></div>` : ''}
          ${heads.length ? `<table class="heads-roles"><tbody>${heads.map((h) => `
            <tr data-head="${escapeHtml(h.head)}"><td class="hh">H${escapeHtml(h.head)}</td><td><span class="badge hyp sm">HYP</span></td><td>${escapeHtml(h.role)}<div class="dim ev">${escapeHtml(h.evidence ?? '')}</div></td></tr>`).join('')}</tbody></table>` : ''}`;
        body.querySelectorAll('tr[data-head]').forEach((tr) => tr.addEventListener('click', () => this.store.select(this.layer, Number(tr.dataset.head))));
      },
    });
  }

  _alerts() {
    const sec = section('Alerts', 'alerts-sec');
    const list = el('ol', 'ins-alerts');
    sec.root.append(list);
    this.$body.append(sec.root);
    let key = null;
    this.parts.push({
      name: 'alerts',
      cursor: () => {
        const s = this.store;
        const items = recentAlerts(s.frames, s.cursor, 8, this.layer);
        const activeFrom = s.frames[Math.max(0, s.cursor - ALERT_WINDOW + 1)]?.step ?? Infinity;
        const k = items.map((a) => `${a.step}|${a.kind}`).join(';') + `@${activeFrom}`;
        if (k === key) return;
        key = k;
        sec.root.classList.toggle('has', items.length > 0);
        sec.ro.textContent = items.length ? `${items.length}${items.length === 8 ? '+' : ''} up to step ${s.current()?.step ?? '—'}` : '';
        list.innerHTML = items.length ? items.map((a) => {
          const ev = Object.entries(a.evidence ?? {}).map(([kk, v]) => `${escapeHtml(kk)}=${escapeHtml(typeof v === 'number' ? fmtNum(v) : String(v))}`).join('  ');
          const active = a.step >= activeFrom;
          return `<li class="${active ? 'active' : ''}" data-step="${escapeHtml(a.step)}"><div class="a-h"><span class="a-kind">${escapeHtml(alertName(a.kind))}</span><span class="a-step">step ${escapeHtml(a.step)}</span>${active ? '<span class="a-act">active</span>' : ''}</div>
            <div class="a-msg">${escapeHtml(a.message ?? '')}</div>${ev ? `<div class="a-ev">${ev}</div>` : ''}</li>`;
        }).join('') : '<li class="none">No alerts for this layer up to this step.</li>';
        list.querySelectorAll('li[data-step]').forEach((li) => li.addEventListener('click', () => {
          const i = s.frames.findIndex((f) => f.step === Number(li.dataset.step));
          if (i >= 0) s.setCursor(i);
        }));
      },
    });
  }

  /** Generic time chart part: draw(base) -> mapping; dots(frame) -> [{y,color}]; readout(frame) -> string. */
  _timeChart(name, title, { height = 128, caption = '', draw, dots = () => [], readout = null }) {
    const sec = section(title);
    const c = chartBox(height, caption);
    sec.root.append(...c.nodes);
    this.$body.append(sec.root);
    let map = null;
    const part = {
      name,
      data: () => { map = draw(c.base); },
      cursor: (f) => {
        cursorOverlay(c.ov, map?.x ? map : null, f?.step, f ? dots(f) : []);
        if (readout) sec.ro.textContent = f ? readout(f) : '';
      },
    };
    this.parts.push(part);
    return { sec, c, part };
  }

  _activations() {
    const s = this.store, id = this.layer;
    const hist = s.history(id, 'act_hist'), edges = s.history(id, 'hist_edges');
    this._timeChart('act-heatmap', 'Activations over time', {
      height: 150,
      caption: 'Colour: log₁₀(1 + count) of activations per bin; one column per recorded step (merged when dense). Vertical line: cursor.',
      draw: (cv) => {
        const m = histMatrix(hist, edges, { maxCols: Math.max(50, Math.round(cv.clientWidth - 70)) });
        return heatmap(cv, m?.matrix ?? [], { xEdges: m?.xEdges, yEdges: m?.yEdges, xDomain: this.xDomain, vmin: 0, vmax: m?.vmax ?? null,
          xLabel: 'training step', yLabel: 'activation', colorbarLabel: '$\\log_{10}(1+n)$', empty: 'No histogram data' });
      },
      readout: (f) => {
        const st = f.layers?.[id];
        return st ? `μ ${fmtNum(st.act_mean)}  σ ${fmtNum(st.act_std)}` : 'no data at this step';
      },
    });
    // current histogram (depends on the cursor only)
    const sec = section('Activations at cursor');
    const c = chartBox(112, '');
    sec.root.append(...c.nodes);
    this.$body.append(sec.root);
    let lastKey = null;
    this.parts.push({
      name: 'act-hist',
      cursor: (f) => {
        const st = f?.layers?.[id];
        const key = `${f?.step}|${c.base.clientWidth}`;
        if (key === lastKey) return;
        lastKey = key;
        histogram(c.base, st?.act_hist, st?.hist_edges, { xLabel: 'activation', yLabel: 'count',
          empty: f ? 'No histogram at this step' : 'No frame' });
        const n = st?.act_hist?.reduce?.((a, b) => a + (isNum(b) ? b : 0), 0);
        sec.ro.textContent = f ? `step ${f.step}${n ? ` · n = ${fmtCount(n)}` : ''}` : '';
      },
      data: () => { lastKey = null; },
    });
  }

  _deadSat() {
    const s = this.store, id = this.layer;
    const dead = s.history(id, 'dead_frac'), sat = s.history(id, 'sat_frac');
    let pd = [], ps = [];
    this._timeChart('dead-sat', 'Dead / saturated fraction', {
      height: 118,
      caption: 'Fraction of sampled units that are dead (never active) or saturated, per recorded step.',
      draw: (cv) => {
        pd = toPoints(dead); ps = toPoints(sat);
        return lineChart(cv, [
          { points: pd, color: STYLE.series[0], label: 'dead' },
          { points: ps, color: STYLE.series[1], label: 'saturated' },
        ], { xLabel: 'training step', yLabel: 'fraction', yDomain: [0, 1], xDomain: this.xDomain, empty: 'No dead / saturation data' });
      },
      dots: (f) => [{ y: valueAt(pd, f.step), color: STYLE.series[0] }, { y: valueAt(ps, f.step), color: STYLE.series[1] }],
      readout: (f) => { const st = f.layers?.[id]; return st ? `dead ${fmtNum(st.dead_frac)}  sat ${fmtNum(st.sat_frac)}` : ''; },
    });
  }

  _noParams(title, why) {
    const sec = section(title, 'compact');
    sec.root.append(el('p', 'msg', why));
    this.$body.append(sec.root);
  }

  _grad() {
    const s = this.store, id = this.layer;
    if (!this.node.params) return this._noParams('Gradient norm $\\|\\nabla W\\|_2$', '<b>n/a</b> — parameter-free layer: there is no weight gradient to measure.');
    const g = s.history(id, 'grad_norm');
    let pts = [];
    this._timeChart('grad', 'Gradient norm $\\|\\nabla W\\|_2$', {
      caption: 'L2 norm of the weight gradient at each recorded step (log scale).',
      draw: (cv) => {
        pts = toPoints(g);                          // zeros kept: drawn on the log floor
        return lineChart(cv, [{ points: pts, color: STYLE.series[0] }], { xLabel: 'training step', yLabel: '$\\|\\nabla W\\|_2$', logY: true,
          xDomain: this.xDomain, empty: 'No gradient recorded' });
      },
      dots: (f) => [{ y: valueAt(pts, f.step) }],
      readout: (f) => `‖∇W‖₂ ${fmtNum(f.layers?.[id]?.grad_norm)}`,
    });
  }

  _update() {
    const s = this.store, id = this.layer;
    if (!this.node.params) return this._noParams('Update ratio $\\|\\Delta W\\|/\\|W\\|$', '<b>n/a</b> — parameter-free layer: no weights are updated.');
    const u = s.history(id, 'update_ratio');
    let pts = [];
    this._timeChart('update', 'Update ratio $\\|\\Delta W\\|/\\|W\\|$', {
      caption: 'Relative weight change per optimiser step (log scale). Shaded: typical range 10⁻⁴–10⁻²; below it weights are stalling, above it training may be unstable.',
      draw: (cv) => {
        pts = toPoints(u);
        return lineChart(cv, [{ points: pts, color: STYLE.series[0] }], { xLabel: 'training step', yLabel: '$\\|\\Delta W\\|/\\|W\\|$', logY: true,
          band: UPDATE_BAND, bandLabel: 'typical', xDomain: this.xDomain, empty: 'No update ratio recorded' });
      },
      dots: (f) => [{ y: valueAt(pts, f.step) }],
      readout: (f) => `${fmtNum(f.layers?.[id]?.update_ratio)}`,
    });
  }

  _featureMaps() {
    const id = this.layer;
    const sec = section('Feature maps at cursor');
    const grid = el('div', 'tiles');
    sec.root.append(grid, el('p', 'cap', 'First sample of the batch, first sampled channels; each map pooled to 16×16 and min–max normalised (viridis: low → high).'));
    this.$body.append(sec.root);
    const sampled = this.node.sampled_units ?? [];
    let cells = [];
    this.parts.push({
      name: 'fmaps',
      cursor: (f) => {
        const st = f?.layers?.[id];
        const maps = st?.feature_maps;
        if (!Array.isArray(maps) || !maps.length) {
          cells = [];
          grid.innerHTML = `<p class="msg">${f?.trimmed?.payload ? `<b>Trimmed</b> — thumbnails are kept for the newest ${FULL_PAYLOAD_FRAMES} frames only.` : '<b>No data</b> — no feature maps recorded at this step.'}</p>`;
          sec.ro.textContent = '';
          return;
        }
        if (cells.length !== maps.length) {
          grid.innerHTML = '';
          cells = maps.map((_, i) => {
            const fig = el('figure', 'tile');
            const cv = el('canvas');
            fig.append(cv, el('figcaption', '', `ch ${escapeHtml(sampled[i] ?? i)}`));
            fig.addEventListener('click', () => this.store.select(id, sampled[i] ?? i));
            grid.append(fig);
            return cv;
          });
        }
        maps.forEach((b, i) => patternTile(cells[i], b));
        sec.ro.textContent = `step ${f.step} · ${maps.length} maps`;
      },
    });
  }

  _heads() {
    const s = this.store, id = this.layer;
    const sec = section('Attention heads at cursor');
    const wrap = el('div', 'heads');
    sec.root.append(wrap, el('p', 'cap', 'Pattern: batch-mean attention, query ↓ × key →, pooled to 16×16. Entropy H/log S ∈ [0, 1]: 0 = one key, 1 = uniform. diag / prev / first: attention mass on self, previous and first token.'));
    this.$body.append(sec.root);
    let rows = [];
    this.parts.push({
      name: 'heads',
      cursor: (f) => {
        const a = f?.layers?.[id]?.attn;
        const ent = a?.entropy;
        if (!a || !Array.isArray(ent) || !ent.length) {
          rows = [];
          wrap.innerHTML = '<p class="msg"><b>No data</b> — no attention statistics at this step (e.g. fused attention kernels do not expose weights).</p>';
          sec.ro.textContent = '';
          return;
        }
        if (rows.length !== ent.length) {
          wrap.innerHTML = `<div class="head-axis"><span></span><span class="ax"><i>0</i><i>0.5</i><i>1</i></span></div>`;
          rows = ent.map((_, h) => {
            const r = el('div', 'head');
            r.innerHTML = `<canvas class="pat"></canvas><div class="hb"><div class="hn"><b>H${h}</b><span class="hrole dim"></span></div>
              <div class="bar"><i></i></div><div class="hv"></div></div>`;
            r.addEventListener('click', () => s.select(id, h));
            wrap.append(r);
            return { r, cv: r.querySelector('.pat'), bar: r.querySelector('.bar i'), hv: r.querySelector('.hv'), role: r.querySelector('.hrole') };
          });
        }
        const heads = s.roles?.[id]?.heads ?? [];
        const sel = s.selection.unit;
        ent.forEach((e, h) => {
          const R = rows[h];
          const ok = patternTile(R.cv, a.patterns?.[h]);
          R.cv.title = ok ? '' : (f.trimmed?.payload ? `pattern trimmed (older than ${FULL_PAYLOAD_FRAMES} frames)` : 'no pattern recorded');
          const v = isNum(e) ? Math.max(0, Math.min(1, e)) : null;
          R.bar.style.width = v === null ? '0' : `${(v * 100).toFixed(1)}%`;
          R.bar.parentElement.classList.toggle('na', v === null);
          R.hv.textContent = `H ${fmtNum(e, 2)}  diag ${fmtNum(a.diag?.[h], 2)}  prev ${fmtNum(a.prev?.[h], 2)}  first ${fmtNum(a.first?.[h], 2)}`;
          R.role.textContent = heads.find((x) => x.head === h)?.role ?? '';
          R.r.classList.toggle('sel', sel === h);
        });
        sec.ro.textContent = `step ${f.step} · ${ent.length} heads`;
      },
    });
    // entropy per head vs step
    const hist = s.history(id, 'attn');
    const nHeads = this.node.meta?.n_heads ?? this.node.meta?.heads ?? this.node.sampled_units?.length ?? 0;
    let series = [];
    this._timeChart('entropy', 'Head entropy $H/\\log S$ over time', {
      height: 128,
      caption: 'Normalised attention entropy per head; falling entropy = the head is sharpening onto specific keys.',
      draw: (cv) => {
        let n = nHeads;                         // a loop, not Math.max(...spread): live runs reach 1e5 frames
        for (const e of hist) { const k = e.v?.entropy?.length ?? 0; if (k > n) n = k; }
        series = Array.from({ length: n }, (_, h) => ({
          points: toPoints(hist, { pick: (v) => v.entropy?.[h] }), color: headColor(h), label: `H${h}`,
        }));
        return lineChart(cv, series, { xLabel: 'training step', yLabel: '$H/\\log S$', yDomain: [0, 1], xDomain: this.xDomain, empty: 'No entropy recorded' });
      },
      dots: (f) => series.map((se) => ({ y: valueAt(se.points, f.step), color: se.color })),
    });
  }

  _units() {
    const s = this.store, id = this.layer, node = this.node;
    const word = node.kind === 'attention' ? 'Heads' : node.kind === 'conv' ? 'Channels' : 'Units';
    const sec = section(`${word}: mean $|a|$ at cursor`);
    const c = chartBox(108, `Click a bar (or a ${word.toLowerCase().slice(0, -1)} in the 3D view) to inspect it. Colour as in the 3D view: normalised by the run maximum.`);
    sec.root.append(...c.nodes);
    this.$body.append(sec.root);
    const sampled = node.sampled_units?.length ? node.sampled_units : null;
    let geo = null;
    c.ov.addEventListener('click', (e) => {
      if (!geo) return;
      const r = c.ov.getBoundingClientRect();
      const i = Math.floor((e.clientX - r.left - geo.x0) / geo.bw);
      if (i >= 0 && i < geo.n) s.select(id, sampled ? sampled[i] : i);
    });
    c.ov.style.cursor = 'pointer';
    let lastKey = null;
    this.parts.push({
      name: 'units',
      data: () => { lastKey = null; },
      cursor: (f) => {
        const ua = f?.layers?.[id]?.unit_act;
        const sel = unitIndex(node, s.selection.unit);
        const key = `${f?.step}|${sel}|${c.base.clientWidth}|${s.runStats.unitMax.get(id)}`;
        if (key === lastKey) return;
        lastKey = key;
        geo = this._drawUnits(c.base, ua, sel, f);
        sec.ro.textContent = ua?.length ? `${ua.length} sampled` : '';
      },
    });
  }

  _drawUnits(cv, ua, sel, f) {
    const { ctx, w, h, dpr } = prepCanvas(cv);
    const m = { l: STYLE.margin.l, r: STYLE.margin.r, t: 8, b: 34 };
    const plot = { x: m.l, y: m.t, w: w - m.l - m.r, h: h - m.t - m.b };
    const lw = Math.max(1, Math.round(dpr)) / dpr;
    if (!ua || !ua.length) {
      ctx.fillStyle = STYLE.empty; ctx.font = STYLE.small; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(f?.trimmed?.units ? `Unit data trimmed (older than ${UNIT_ACT_FRAMES} frames)` : 'No unit data at this step', w / 2, h / 2);
      return null;
    }
    const runMax = this.store.runStats.unitMax.get(this.layer) ?? 0;
    let cur = 0;
    for (const v of ua) if (isNum(v) && v > cur) cur = v;
    const t = niceTicks(0, Math.max(runMax, cur, 1e-12), 3);
    const y = (v) => plot.y + plot.h - (v / t.hi) * plot.h;
    const n = ua.length, bw = plot.w / n;
    // y gridlines + axis
    ctx.strokeStyle = STYLE.grid; ctx.lineWidth = lw;
    ctx.beginPath();
    for (const v of t.ticks) if (v > 0) { const py = Math.round(y(v) * dpr) / dpr + 0.5 / dpr; ctx.moveTo(plot.x, py); ctx.lineTo(plot.x + plot.w, py); }
    ctx.stroke();
    for (let i = 0; i < n; i++) {
      const v = ua[i];
      const x0 = plot.x + i * bw;
      if (!isNum(v)) { ctx.fillStyle = STYLE.grid; ctx.fillRect(x0 + bw * 0.15, plot.y + plot.h - 2, Math.max(1, bw * 0.7), 2); continue; }
      const a = runMax > 0 ? v / runMax : 0;
      ctx.fillStyle = v < 1e-6 ? STYLE.dead : rampCss(a);
      const top = y(v);
      ctx.fillRect(x0 + (bw > 3 ? bw * 0.12 : 0), top, Math.max(1 / dpr, bw > 3 ? bw * 0.76 : bw), plot.y + plot.h - top);
    }
    if (sel >= 0 && sel < n) {
      const x0 = plot.x + sel * bw;
      ctx.strokeStyle = STYLE.cursor; ctx.lineWidth = 1;
      ctx.strokeRect(x0 - 1.5, plot.y - 1, bw + 3, plot.h + 1);
    }
    ctx.strokeStyle = STYLE.axis; ctx.lineWidth = lw;
    ctx.beginPath();                              // MATLAB box with inward ticks (left / right)
    ctx.rect(plot.x + 0.5, plot.y + 0.5, plot.w - 1, plot.h);
    for (const v of t.ticks) { const py = y(v); ctx.moveTo(plot.x, py); ctx.lineTo(plot.x + 4, py); ctx.moveTo(plot.x + plot.w, py); ctx.lineTo(plot.x + plot.w - 4, py); }
    ctx.stroke();
    ctx.font = STYLE.font; ctx.fillStyle = STYLE.tick; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const v of t.ticks) ctx.fillText(fmtTick(v, t.step), plot.x - 5, y(v));
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    const xt = niceTicks(0, n - 1, 5);
    for (const v of xt.ticks) if (v <= n - 1) ctx.fillText(String(v), plot.x + (v + 0.5) * bw, plot.y + plot.h + 4);
    ctx.textBaseline = 'alphabetic';
    const allSampled = (this.node.sampled_units?.length ?? n) >= (this.node.n_units ?? n);
    drawMath(ctx, this.node.kind === 'attention' ? 'head' : allSampled ? (this.node.kind === 'conv' ? 'channel' : 'unit')
      : 'sampled unit (ordinal)', plot.x + plot.w / 2, h - 2, { align: 'center' });
    ctx.save(); ctx.translate(13, plot.y + plot.h / 2); ctx.rotate(-Math.PI / 2);
    drawMath(ctx, 'mean $|a|$', 0, 0, { align: 'center' }); ctx.restore();
    return { x0: plot.x, bw, n };
  }

  // unit view ------------------------------------------------------------------------------------

  _buildUnit() {
    if (!this.$unitHost) return;
    this.parts = this.parts.filter((p) => !p.unitPart);
    this.$unitHost.innerHTML = '';
    this.$unit = null;
    const s = this.store, id = this.layer, node = this.node;
    const unit = s.selection.unit;
    if (unit === null || unit === undefined) return;
    const idx = unitIndex(node, unit);
    const isHead = node.kind === 'attention';
    const name = isHead ? `Head ${unit}` : node.kind === 'conv' ? `Channel ${unit}` : `Unit ${unit}`;
    const host = el('div', 'unit-view');
    this.$unit = host;
    this.$unitHost.append(host);
    const bar = el('div', 'unit-bar', `<span class="t">${escapeHtml(name)}</span><span class="dim">${idx >= 0 ? `sample #${escapeHtml(idx)}` : 'not sampled'}</span><button class="uclose" type="button" title="back to layer">✕</button>`);
    bar.querySelector('.uclose').addEventListener('click', () => s.select(id, null));
    host.append(bar);

    // unit activation vs step
    const sec = section(`${name}: mean $|a|$ over time`);
    const c = chartBox(118, 'Mean absolute activation of this unit over the batch, per recorded step.');
    sec.root.append(...c.nodes);
    host.append(sec.root);
    let pts = [], map = null;
    this.parts.push({
      name: 'unit-act', unitPart: true,
      data: () => {
        pts = idx >= 0 ? s.unitHistory(id, idx).map((e) => ({ x: e.step, y: isNum(e.v) ? e.v : null })) : [];
        map = lineChart(c.base, [{ points: pts, color: STYLE.series[0] }], { xLabel: 'training step', yLabel: 'mean $|a|$', xDomain: this.xDomain,
          empty: idx >= 0 ? 'No unit history' : 'Unit not in the sampled set' });
      },
      cursor: (f) => {
        cursorOverlay(c.ov, map?.x ? map : null, f?.step, f ? [{ y: valueAt(pts, f.step) }] : []);
        sec.ro.textContent = f ? `${fmtNum(valueAt(pts, f.step))} @ ${f.step}` : '';
      },
    });

    // top-activating inputs
    const tk = section('Top-activating inputs');
    const list = el('div', 'topk');
    tk.root.append(list);
    host.append(tk.root);
    this.parts.push({
      name: 'topk', unitPart: true,
      roles: () => this._renderTopk(list, tk.ro, unit),
    });
    this._freshUnit = true;
    this._mark('cursor');
  }

  _renderTopk(list, ro, unit) {
    const all = this.store.topk?.[this.layer];
    const entries = all?.[String(unit)];
    if (!all || !Object.keys(all).length) {
      ro.textContent = '';
      list.innerHTML = '<p class="msg"><b>None</b> — no top-k inputs recorded for this layer (inputs need a text decoder, token ids or images).</p>';
      return;
    }
    if (!Array.isArray(entries) || !entries.length) {
      const have = Object.keys(all).slice(0, 12).join(', ');
      ro.textContent = '';
      list.innerHTML = `<p class="msg"><b>None</b> — no samples recorded for this unit. Units with samples: ${escapeHtml(have)}${Object.keys(all).length > 12 ? ', …' : ''}.</p>`;
      return;
    }
    const sorted = dedupTopk(entries);               // overlapping windows of one input collapse to the best
    const merged = entries.length - sorted.length;
    ro.textContent = `top ${sorted.length} by activation${merged ? ` · ${merged} overlapping merged` : ''}`;
    const imgs = sorted.filter((e) => sampleKind(e.sample) === 'image');
    list.className = `topk ${imgs.length === sorted.length ? 'images' : 'texts'}`;
    list.innerHTML = '';
    sorted.forEach((e, i) => {
      const kind = sampleKind(e.sample);
      const item = el('div', `tk tk-${kind}`);
      const meta = `<span class="rk">${i + 1}</span><span class="val">${escapeHtml(fmtNum(e.value))}</span><span class="st">step ${escapeHtml(e.step ?? '—')}</span>`;
      if (kind === 'image') {
        item.innerHTML = `<canvas class="img"></canvas><div class="tk-meta">${meta}</div>`;
        patternTile(item.querySelector('canvas'), e.sample.image);
      } else if (kind === 'text') {
        const txt = escapeHtml(e.sample).replace(/\n/g, '<span class="nl">↵</span>').replace(/\t/g, '<span class="nl">⇥</span>');
        item.innerHTML = `<div class="tk-meta">${meta}</div><div class="txt">${txt}</div>`;
      } else if (kind === 'tokens') {
        const t = e.sample.slice(0, 48).join(' ') + (e.sample.length > 48 ? ' …' : '');
        item.innerHTML = `<div class="tk-meta">${meta}<span class="dim">token ids</span></div><div class="txt">${escapeHtml(t)}</div>`;
      } else {
        item.innerHTML = `<div class="tk-meta">${meta}</div><div class="txt dim">(sample has no displayable representation)</div>`;
      }
      list.append(item);
    });
  }
}
