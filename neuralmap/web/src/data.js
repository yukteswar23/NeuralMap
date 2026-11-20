// DataClient: one interface over two transports.
//   static mode (runPath set): plain files of a run directory, served by any static server.
//   API mode   (default)     : the NeuralMap server's REST endpoints + SSE stream.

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

const BACKOFF_MIN = 1000;
const BACKOFF_MAX = 10000;

export class DataClient {
  constructor({ base = '', token = null, runPath = null } = {}) {
    this.base = base.replace(/\/$/, '');
    this.token = token;
    this.runPath = runPath ? runPath.replace(/\/$/, '') : null;
    this.live = false;
    this.nFrames = 0;      // frames delivered so far (index into the server's frame list)
    this.lastStep = -Infinity;
    this._es = null;
    this._timer = null;
    this._closed = false;
  }

  get isStatic() { return this.runPath !== null; }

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
    frames = this._accept(frames ?? []);
    return { meta: meta ?? {}, graph: graph ?? null, frames, topk: topk ?? {}, roles: roles ?? {}, live: this.live };
  }

  /** Keep only frames newer than anything delivered; advances the frame counter. */
  _accept(frames) {
    const out = [];
    for (const f of frames) {
      this.nFrames++;
      if (typeof f?.step === 'number' && f.step > this.lastStep) {
        this.lastStep = f.step;
        out.push(f);
      }
    }
    return out;
  }

  /**
   * Live mode only. Opens the SSE stream with exponential-backoff reconnect (1 s -> 10 s).
   * Gaps (frames published while disconnected) are filled from /api/frames?from=<n>.
   * onStatus(state, info): state in 'connecting' | 'live' | 'reconnecting' | 'idle'.
   * Returns { close() }.
   */
  connect({ onGraph = () => {}, onFrame = () => {}, onRoles = () => {}, onStatus = () => {} } = {}) {
    if (!this.live || this.isStatic) {
      onStatus('idle', {});
      return { close() {} };
    }
    this._closed = false;
    let delay = BACKOFF_MIN;
    let filling = false;
    let buffered = [];

    const deliver = (frames) => { for (const f of this._accept(frames)) onFrame(f); };

    const fillGap = async () => {
      filling = true;
      try {
        const missing = await this._get(`/api/frames?from=${this.nFrames}`);
        deliver(missing ?? []);
      } catch (err) {
        console.warn('[neuralmap] gap fill failed', err);
      } finally {
        filling = false;
        const pending = buffered;
        buffered = [];
        deliver(pending);
      }
    };

    const parse = (ev) => {
      try { return JSON.parse(ev.data); } catch { return null; }
    };

    const open = () => {
      if (this._closed) return;
      onStatus('connecting', {});
      const es = new EventSource(this.url('/api/stream'));
      this._es = es;
      es.addEventListener('hello', (ev) => {
        const hello = parse(ev) ?? {};
        delay = BACKOFF_MIN;
        onStatus('live', hello);
        if ((hello.frames ?? 0) > this.nFrames) fillGap();
      });
      es.addEventListener('graph', (ev) => { const g = parse(ev); if (g) onGraph(g); });
      es.addEventListener('roles', (ev) => { const r = parse(ev); if (r) onRoles(r); });
      es.addEventListener('frame', (ev) => {
        const f = parse(ev);
        if (!f) return;
        if (filling) buffered.push(f); else deliver([f]);
      });
      es.onerror = () => {
        es.close();
        if (this._es === es) this._es = null;
        if (this._closed) return;
        onStatus('reconnecting', { delay });
        this._timer = setTimeout(open, delay);
        delay = Math.min(delay * 2, BACKOFF_MAX);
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
