// DataClient: one interface over two transports.
//   static mode (runPath set): plain files of a run directory, served by any static server.
//   API mode   (default)     : the NeuralMap server's REST endpoints + SSE stream.
//
// Frame accounting (API mode): `nFrames` is the client's position in the server's frame list, i.e. the
// `from` for /api/frames. It advances only for frames actually accepted (new step) and, after a gap fill,
// to max(nFrames, from + returned.length). Duplicates never advance it, so a later reconnect can never
// skip frames published while the client was disconnected.
//
// Census (spec §4): censusSource() is the census fetch abstraction (census.js) bound to this client's base,
// token and run path; live sessions announce each new census with an SSE `census` event (onCensus).

import { censusSource } from './census.js';

export class HttpError extends Error {
  constructor(url, status) {
    super(`${status} ${url}`);
    this.url = url;
    this.status = status;
  }
}

export function parseNdjson(text) {
  const out = [];
  for (const line of text.split('\n')) {
    const s = line.trim();
    if (s) out.push(JSON.parse(s));
  }
  return out;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export class DataClient {
  /**
   * base: URL prefix (API mode) · token: appended as ?token= to API requests ·
   * runPath: static mode run directory · backoff: reconnect / gap-fill retry backoff in ms (1 s -> 10 s) ·
   * heldMax: cap on stream frames held while a gap fill is pending; beyond it they are dropped and the
   *          fill simply runs again (the server still has them)
   */
  constructor({ base = '', token = null, runPath = null, backoff = { min: 1000, max: 10000 }, heldMax = 5000 } = {}) {
    this.base = base.replace(/\/$/, '');
    this.token = token;
    this.runPath = runPath ? runPath.replace(/\/$/, '') : null;
    this.backoff = backoff;
    this.heldMax = heldMax;
    this.live = false;
    this.nFrames = 0;            // position in the server's frame list (see header)
    this.lastStep = -Infinity;   // newest step delivered
    this.hasGraph = false;
    this._graphKey = null;       // JSON of the last graph handed out (re-fetches deliver only changes)
    this._es = null;
    this._timer = null;
    this._closed = false;
  }

  get isStatic() { return this.runPath !== null; }

  async neuronAction(action, neuron) {
    if (this.isStatic || !this.live) throw new Error('live action unavailable');
    const res = await fetch(this.url(`/api/${action}?neuron=${encodeURIComponent(neuron)}`), { cache: 'no-store' });
    if (!res.ok) throw new HttpError(res.url, res.status);
    return res.json();
  }

  probeUrl(name) {
    return this.isStatic ? `${this.runPath}/probe/${name}` : this.url(`/api/probe/${name.replace(/\.json$/, '')}`);
  }

  async probeMeta() {
    const url = this.isStatic ? `${this.runPath}/probe/meta.json` : '/api/probe/meta';
    return this._get(url, { optional: true });
  }

  async probeText() {
    const url = this.isStatic ? `${this.runPath}/probe/text.json` : '/api/probe/text';
    return this._get(url, { optional: true });
  }

  async annotations() {
    if (this.isStatic) return this._get(`${this.runPath}/annotations.ndjson`, { optional: true, text: true }).then((t) => t ? parseNdjson(t) : []);
    return (await this._get('/api/annotations', { optional: true }))?.annotations ?? [];
  }

  async ask(question) {
    if (this.isStatic) throw new Error('Ask is available only from a live NeuralMap server');
    return this._post('/api/ask', { question });
  }

  async addAnnotation(payload) {
    if (this.isStatic) throw new Error('Recorded static runs are read-only');
    return (await this._post('/api/annotations', payload)).annotation;
  }

  async _post(path, payload) {
    const url = this.url(path);
    const res = await fetch(url, { method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    let data = null; try { data = await res.json(); } catch {}
    if (!res.ok) throw new Error(data?.error ?? `${res.status} ${url}`);
    return data;
  }

  /** Census transport for this run (API: /api/census*, static: <run>/census/*). */
  censusSource() {
    return censusSource({ base: this.base, token: this.isStatic ? null : this.token, runPath: this.runPath });
  }

  url(path) {
    const u = this.base + path;
    if (!this.token || this.isStatic) return u;
    return u + (u.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(this.token);
  }

  async _get(path, { optional = false, text = false } = {}) {
    const url = this.url(path);
    let res;
    try {
      res = await fetch(url, { cache: 'no-store' });
    } catch (err) {
      if (optional) return null;
      throw new Error(`network error fetching ${url}`);
    }
    if (!res.ok) {
      if (optional) return null;
      throw new HttpError(url, res.status);
    }
    return text ? res.text() : res.json();
  }

  async init() {
    let meta, graph, frames, topk, roles;
    if (this.isStatic) {
      const p = this.runPath;
      [meta, graph, frames, topk, roles] = await Promise.all([
        this._get(`${p}/meta.json`, { optional: true }),
        this._get(`${p}/graph.json`),
        this._get(`${p}/frames.ndjson`, { optional: true, text: true }).then((t) => (t ? parseNdjson(t) : [])),
        this._get(`${p}/topk.json`, { optional: true }),
        this._get(`${p}/roles.json`, { optional: true }),
      ]);
      frames = (frames ?? []).filter((f) => typeof f?.step === 'number').sort((a, b) => a.step - b.step);
      this.live = false;
    } else {
      meta = await this._get('/api/meta');
      [graph, frames, topk, roles] = await Promise.all([
        this._get('/api/graph', { optional: true }),     // 404 until the first forward pass in live mode
        this._get('/api/frames?from=0'),
        this._get('/api/topk', { optional: true }),
        this._get('/api/roles', { optional: true }),
      ]);
      this.live = !!meta?.live;
    }
    const raw = frames ?? [];
    frames = this._accept(raw);
    this.nFrames = Math.max(this.nFrames, raw.length);
    this.hasGraph = !!graph;
    this._graphKey = graph ? JSON.stringify(graph) : null;
    return { meta: meta ?? {}, graph: graph ?? null, frames, topk: topk ?? {}, roles: roles ?? {}, live: this.live };
  }

  /** Keep only frames newer than anything delivered. Each accepted frame advances nFrames by one. */
  _accept(frames) {
    const out = [];
    for (const f of frames) {
      if (typeof f?.step === 'number' && f.step > this.lastStep) {
        this.lastStep = f.step;
        this.nFrames++;
        out.push(f);
      }
    }
    return out;
  }

  /**
   * Live mode only. Opens the SSE stream with exponential-backoff reconnect.
   * On every `hello`: missing frames are filled from /api/frames?from=<nFrames> (retried with backoff on
   * failure; stream frames are held back meanwhile so delivery stays in order), the graph is re-fetched
   * (delivered only when it changed, e.g. `unsupported` flags added while disconnected), and roles/topk
   * are refreshed.
   *
   *   onFrame(frame)        one live frame from the stream
   *   onFrames(frames)      a batch recovered by a gap fill (falls back to onFrame per frame)
   *   onGraph(graph)        onRoles({roles, topk})
   *   onCensus(entry)       a new census was written (SSE `census`; payload as sent by the server)
   *   onStatus(state, info) state: 'connecting' | 'live' | 'reconnecting' | 'degraded' | 'idle' | 'ended' (training finished)
   *                         'degraded' info: {reason: 'gap-fill', error, retryIn}
   * Returns { close() }.
   */
  connect({ onGraph = () => {}, onFrame = () => {}, onFrames = null, onRoles = () => {}, onStatus = () => {}, onCensus = () => {} } = {}) {
    if (!this.live || this.isStatic) {
      onStatus('idle', {});
      return { close() {} };
    }
    this._closed = false;
    let delay = this.backoff.min;
    let filling = false;      // a gap fill is running; stream frames are held
    let refill = false;       // another hello arrived during the fill: fill again afterwards
    let held = [];

    const deliverBatch = (frames) => {
      const ok = this._accept(frames);
      if (!ok.length) return;
      if (onFrames) onFrames(ok); else ok.forEach(onFrame);
    };
    const deliverOne = (f) => { for (const g of this._accept([f])) onFrame(g); };

    const fillGap = async () => {
      if (filling) { refill = true; return; }
      filling = true;
      let wait = this.backoff.min;
      let failed = false;
      while (!this._closed) {
        refill = false;
        const from = this.nFrames;
        try {
          const missing = (await this._get(`/api/frames?from=${from}`)) ?? [];
          if (this._closed) break;
          deliverBatch(missing);
          this.nFrames = Math.max(this.nFrames, from + missing.length);
          if (failed) onStatus(ended ? 'ended' : 'live', { recovered: true });
          failed = false;
          if (!refill) break;
        } catch (err) {
          failed = true;
          onStatus('degraded', { reason: 'gap-fill', error: String(err?.message ?? err), retryIn: wait });
          await sleep(wait);
          wait = Math.min(wait * 2, this.backoff.max);
        }
      }
      filling = false;
      const pending = held;
      held = [];
      if (this._closed) return;                    // never deliver after close()
      for (const f of pending) deliverOne(f);
    };

    const deliverGraph = (g) => {
      const key = JSON.stringify(g);
      if (key === this._graphKey || this._closed) return;
      this._graphKey = key;
      this.hasGraph = true;
      onGraph(g);
    };

    const refreshAux = async () => {
      try {
        const g = await this._get('/api/graph', { optional: true });
        if (g) deliverGraph(g);
        const [roles, topk] = await Promise.all([
          this._get('/api/roles', { optional: true }),
          this._get('/api/topk', { optional: true }),
        ]);
        if (roles || topk) onRoles({ roles: roles ?? undefined, topk: topk ?? undefined });
      } catch (err) {
        console.warn('[neuralmap] refresh after hello failed', err);
      }
    };

    const parse = (ev) => {
      try { return JSON.parse(ev.data); } catch { return null; }
    };

    let ended = false;
    const open = () => {
      if (this._closed) return;
      onStatus('connecting', {});
      const es = new EventSource(this.url('/api/stream'));
      this._es = es;
      es.addEventListener('hello', (ev) => {
        const hello = parse(ev) ?? {};
        delay = this.backoff.min;
        ended = hello.live === false;
        onStatus(ended ? 'ended' : 'live', hello);
        if ((hello.frames ?? 0) > this.nFrames || filling) fillGap();
        refreshAux();
      });
      es.addEventListener('graph', (ev) => {
        const g = parse(ev);
        if (g) deliverGraph(g);
      });
      es.addEventListener('end', () => { ended = true; onStatus('ended', {}); });
      es.addEventListener('roles', (ev) => { const r = parse(ev); if (r) onRoles(r); });
      es.addEventListener('census', (ev) => { if (!this._closed) onCensus(parse(ev) ?? {}); });
      es.addEventListener('frame', (ev) => {
        const f = parse(ev);
        if (!f) return;
        if (!filling) { deliverOne(f); return; }
        held.push(f);
        if (held.length > this.heldMax) { held = []; refill = true; }   // re-fetched by the next fill pass
      });
      es.onerror = () => {
        es.close();
        if (this._es === es) this._es = null;
        if (this._closed) return;
        if (ended) { onStatus('ended', {}); return; }   // training is over: nothing more will arrive
        onStatus('reconnecting', { delay });
        this._timer = setTimeout(open, delay);
        delay = Math.min(delay * 2, this.backoff.max);
      };
    };

    open();
    return { close: () => this.close() };
  }

  close() {
    this._closed = true;
    clearTimeout(this._timer);
    if (this._es) { this._es.close(); this._es = null; }
  }
}
