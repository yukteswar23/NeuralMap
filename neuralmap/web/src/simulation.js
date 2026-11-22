// Architecture signal laboratory: continuously replays measured activation/gradient carriers through
// the current graph without changing the recorded run. The pure helpers are exported for Node tests.

const finite = (x) => Number.isFinite(x);

export function probeTileRect(sheet, index) {
  if (!sheet || !Number.isInteger(index) || index < 0 || index >= sheet.count) return null;
  return { x: (index % sheet.cols) * sheet.tile_w, y: Math.floor(index / sheet.cols) * sheet.tile_h,
    width: sheet.tile_w, height: sheet.tile_h };
}

export const SCENARIOS = Object.freeze({
  measured: 'Measured frame',
  surge: 'Activation surge',
  vanishing: 'Vanishing gradient',
  exploding: 'Exploding gradient',
  dead_path: 'Dead mid-path',
});

/** Return a shallow, non-mutating frame view for a clearly labelled what-if carrier simulation. */
export function scenarioFrame(frame, graph, scenario = 'measured') {
  if (!frame || scenario === 'measured' || !SCENARIOS[scenario]) return frame;
  const nodes = graph?.nodes ?? [];
  const layers = { ...(frame.layers ?? {}) };
  const mid = Math.floor((nodes.length - 1) / 2);
  nodes.forEach((node, index) => {
    const source = frame.layers?.[node.id]; if (!source) return;
    const t = nodes.length > 1 ? index / (nodes.length - 1) : 0;
    const next = { ...source };
    if (scenario === 'surge' && source.unit_act) next.unit_act = source.unit_act.map((v) => Number.isFinite(v) ? v * (2 + 8 * t) : v);
    if (scenario === 'vanishing' && Number.isFinite(source.grad_norm)) next.grad_norm = source.grad_norm * 10 ** (-7 * (1 - t));
    if (scenario === 'exploding' && Number.isFinite(source.grad_norm)) next.grad_norm = source.grad_norm * 10 ** (7 * t);
    if (scenario === 'dead_path' && index === mid) {
      if (source.unit_act) next.unit_act = source.unit_act.map(() => 0);
      next.grad_norm = 0;
    }
    layers[node.id] = next;
  });
  return { ...frame, layers, simulation: { scenario, hypothetical: true } };
}

function layerMean(st) {
  const values = st?.unit_act;
  if (!values?.length) return null;
  let sum = 0, n = 0;
  for (const v of values) if (finite(v)) { sum += Math.abs(v); n++; }
  return n ? sum / n : null;
}

export function summarizeSignalFrame(frame, graph) {
  const rows = [];
  for (const node of graph?.nodes ?? []) {
    const st = frame?.layers?.[node.id];
    const activation = layerMean(st);
    const gradient = st?.grad_norm > 0 && finite(st.grad_norm) ? st.grad_norm : null;
    rows.push({ id: node.id, activation, gradient });
  }
  const acts = rows.filter((r) => r.activation !== null);
  const grads = rows.map((r) => r.gradient).filter((v) => v !== null).sort((a, b) => a - b);
  const strongest = acts.reduce((a, b) => !a || b.activation > a.activation ? b : a, null);
  const medianGradient = grads.length ? grads[Math.floor((grads.length - 1) / 2)] : null;
  return {
    layers: rows.length,
    activeLayers: acts.filter((r) => r.activation > 1e-12).length,
    meanActivation: acts.length ? acts.reduce((s, r) => s + r.activation, 0) / acts.length : null,
    medianGradient,
    strongestLayer: strongest?.id ?? null,
    strongestActivation: strongest?.activation ?? null,
    rows,
  };
}

/** Return how many emissions are due and the retained fractional clock. Capped after long inactive tabs. */
export function advanceSimulationClock(clock, dt, rate, cap = 3) {
  const next = Math.max(0, clock) + Math.max(0, dt) * Math.max(0.1, rate);
  const count = Math.min(cap, Math.floor(next));
  return { count, clock: count === cap ? 0 : next - count };
}

const fmt = (v, digits = 3) => v === null || !finite(v) ? '—' : Number(v).toExponential(digits - 1);

export class SignalSimulator {
  constructor(el, store, getFlow, onEmission = () => {}, onScenarioChange = () => {}) {
    this.el = el;
    this.store = store;
    this.getFlow = getFlow;
    this.onEmission = onEmission;
    this.onScenarioChange = onScenarioChange;
    this.running = false;
    this.visible = true;
    this.mode = 'both';
    this.scenario = 'measured';
    this.rate = 1.5;
    this.clock = 0;
    this.emissions = 0;
    this._paintClock = 0;
    this.history = [];
    el.classList.add('signal-lab');
    el.innerHTML = `
      <div class="sl-corner tl"></div><div class="sl-corner tr"></div><div class="sl-corner bl"></div><div class="sl-corner br"></div>
      <div class="sl-head"><div><span class="sl-kicker">Architecture</span><h2>Signal laboratory</h2></div><span class="sl-state">READY</span></div>
      <div class="sl-controls">
        <button class="sl-run" type="button" title="Run or pause the signal simulation (S)">Run simulation</button>
        <select class="sl-mode" aria-label="signal direction"><option value="both">Forward + backward</option><option value="forward">Forward activity</option><option value="backward">Backward gradient</option></select>
      </div>
      <label class="sl-scenario-row"><span>What-if scenario</span><select class="sl-scenario" aria-label="what-if scenario">${Object.entries(SCENARIOS).map(([value,label]) => `<option value="${value}">${label}</option>`).join('')}</select></label>
      <label class="sl-rate">Carrier rate <input type="range" min="0.5" max="4" step="0.5" value="1.5"><output>1.5 Hz</output></label>
      <canvas class="sl-trace" width="480" height="112" aria-label="recent measured signal trace"></canvas>
      <dl class="sl-read">
        <dt>Carriers</dt><dd class="sl-carriers">0</dd><dt>Emissions</dt><dd class="sl-emissions">0</dd>
        <dt>Active layers</dt><dd class="sl-layers">—</dd><dt>Mean |a|</dt><dd class="sl-act">—</dd>
        <dt>Median ‖∇W‖</dt><dd class="sl-grad">—</dd><dt>Strongest route</dt><dd class="sl-route">—</dd>
      </dl>
      <p class="sl-note">Measured-frame replay · no model mutation · click any layer for a magnified focus view</p>`;
    const q = (s) => el.querySelector(s);
    this.$ = { run: q('.sl-run'), mode: q('.sl-mode'), scenario: q('.sl-scenario'), note: q('.sl-note'), rate: q('.sl-rate input'), out: q('.sl-rate output'),
      state: q('.sl-state'), trace: q('.sl-trace'), carriers: q('.sl-carriers'), emissions: q('.sl-emissions'),
      layers: q('.sl-layers'), act: q('.sl-act'), grad: q('.sl-grad'), route: q('.sl-route') };
    this.$.run.addEventListener('click', () => this.toggle());
    this.$.mode.addEventListener('change', () => { this.mode = this.$.mode.value; this.refresh(); });
    this.$.scenario.addEventListener('change', () => {
      this.scenario = this.$.scenario.value;
      const preferred = { surge: 'forward', vanishing: 'backward', exploding: 'backward', dead_path: 'both' }[this.scenario];
      if (preferred) { this.mode = preferred; this.$.mode.value = preferred; }
      const frame = scenarioFrame(this.store.current(), this.store.graph, this.scenario);
      this.getFlow()?.setScenario?.(this.scenario);
      this.onScenarioChange({ scenario: this.scenario, frame });
      this.refresh();
    });
    this.$.rate.addEventListener('input', () => { this.rate = Number(this.$.rate.value); this.$.out.textContent = `${this.rate.toFixed(1)} Hz`; });
    for (const event of ['cursor', 'frames', 'graph']) store.addEventListener(event, () => this.refresh());
    this.refresh();
  }

  setVisible(on) { this.visible = !!on; this.el.hidden = !this.visible; }

  setRunning(on) {
    this.running = !!on;
    this.clock = 0;
    this.el.classList.toggle('running', this.running);
    this.$.run.textContent = this.running ? 'Pause simulation' : 'Run simulation';
    this.$.state.textContent = this.running ? (this.scenario === 'measured' ? 'RUN' : 'WHAT-IF') : 'READY';
    this.$.state.classList.toggle('on', this.running);
  }

  toggle() { this.setRunning(!this.running); }

  _emit() {
    const flow = this.getFlow();
    const frame = scenarioFrame(this.store.current(), this.store.graph, this.scenario);
    if (!flow || !frame) return;
    flow.setScenario?.(this.scenario);
    if (this.mode !== 'backward') flow.pulseForward(frame);
    if (this.mode !== 'forward') flow.pulseBackward(frame, this.store.runStats);
    this.emissions++;
    this.onEmission({ mode: this.mode, frame });
  }

  tick(dt) {
    if (!this.visible) return;
    if (this.running) {
      const next = advanceSimulationClock(this.clock, dt, this.rate);
      this.clock = next.clock;
      for (let i = 0; i < next.count; i++) this._emit();
    }
    this._paintClock += dt;
    if (this._paintClock >= 0.1) { this._paintClock = 0; this.refresh(); }
  }

  refresh() {
    const hypothetical = this.scenario !== 'measured';
    const summary = summarizeSignalFrame(scenarioFrame(this.store.current(), this.store.graph, this.scenario), this.store.graph);
    const flow = this.getFlow();
    this.$.carriers.textContent = String(flow?.alive ?? 0);
    this.$.emissions.textContent = String(this.emissions);
    this.$.layers.textContent = summary.layers ? `${summary.activeLayers} / ${summary.layers}` : '—';
    this.$.act.textContent = fmt(summary.meanActivation);
    this.$.grad.textContent = fmt(summary.medianGradient);
    this.$.route.textContent = summary.strongestLayer ?? '—';
    this.$.state.textContent = this.running ? (hypothetical ? 'WHAT-IF' : 'RUN') : 'READY';
    this.$.state.classList.toggle('hyp', hypothetical);
    this.$.note.textContent = hypothetical
      ? `${SCENARIOS[this.scenario]} · transformed in browser · hypothetical, not recorded evidence`
      : 'Measured-frame replay · no model mutation · click any layer for a magnified focus view';
    this.history.push(summary.meanActivation ?? 0);
    if (this.history.length > 96) this.history.shift();
    this._drawTrace(summary);
  }

  _drawTrace(summary) {
    const canvas = this.$.trace, ctx = canvas.getContext('2d');
    const style = getComputedStyle(this.el);
    const bg = style.getPropertyValue('--bg').trim() || '#000';
    const grid = style.getPropertyValue('--grid').trim() || '#333';
    const ink = style.getPropertyValue('--ink-2').trim() || '#aaa';
    const accent = style.getPropertyValue('--accent').trim() || '#ffd24d';
    const fwd = style.getPropertyValue('--pulse-f').trim() || accent;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = bg; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = grid; ctx.lineWidth = 1;
    for (let x = 0; x <= canvas.width; x += 48) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke(); }
    for (let y = 0; y <= canvas.height; y += 28) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke(); }
    const gradientView = this.mode === 'backward' || this.scenario === 'vanishing' || this.scenario === 'exploding';
    const rows = summary.rows.filter((r) => gradientView ? r.gradient !== null : r.activation !== null);
    const max = Math.max(...rows.map((r) => r.activation ?? 0), 1e-12);
    const barW = rows.length ? canvas.width / rows.length : canvas.width;
    rows.forEach((r, i) => {
      const level = gradientView
        ? Math.max(0.025, Math.min(1, (Math.log10(Math.max(r.gradient, 1e-16)) + 12) / 16))
        : r.activation / max;
      const h = level * (canvas.height - 24);
      const scenarioColor = { surge: '#FF5C7A', vanishing: '#4A91AD', exploding: '#FF355E', dead_path: '#B4B4B4' }[this.scenario];
      ctx.fillStyle = scenarioColor ?? (i === rows.length - 1 ? accent : fwd);
      ctx.globalAlpha = 0.35 + 0.6 * level;
      ctx.fillRect(i * barW + 2, canvas.height - h - 12, Math.max(1, barW - 4), h);
    });
    ctx.globalAlpha = 1; ctx.fillStyle = ink; ctx.font = '20px "Instrument Sans", sans-serif';
    ctx.fillText(`${gradientView ? 'GRADIENT' : this.mode.toUpperCase()}${this.scenario === 'measured' ? '' : ' / SIM'}`, 10, 22);
    ctx.textAlign = 'right'; ctx.fillText(`${summary.activeLayers} ACTIVE`, canvas.width - 10, 22); ctx.textAlign = 'left';
  }
}
