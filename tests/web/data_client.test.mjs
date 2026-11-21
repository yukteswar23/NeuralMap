// node --test tests/web/  — DataClient live-mode behaviour against a mock server (fetch + EventSource).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DataClient } from '../../neuralmap/web/src/data.js';

const tick = (ms = 5) => new Promise((r) => setTimeout(r, ms));

/** A fake NeuralMap server: frame list, optional graph, controllable gap-fill responses. */
function mockServer({ initial = 10, graph = { nodes: [] } } = {}) {
  const srv = {
    frames: Array.from({ length: initial }, (_, i) => ({ step: i, layers: {} })),
    graph,
    roles: { a: { role: 'r' } },
    topk: { a: {} },
    sources: [],
    gate: null,            // when set: (from) => Promise resolved when the fill may answer
    failFills: 0,          // number of /api/frames?from=N (N>0) requests to fail with 500
    requests: [],
  };
  srv.publish = (live = true) => {
    const f = { step: srv.frames.length, layers: {} };
    srv.frames.push(f);
    const es = srv.sources.at(-1);
    if (live && es && !es.closed) es.emit('frame', f);
    return f;
  };
  globalThis.fetch = async (url) => {
    srv.requests.push(url);
    const u = new URL(url, 'http://x');
    const p = u.pathname;
    const respond = (status, body) => ({ ok: status === 200, status, json: async () => body, text: async () => '' });
    if (p === '/api/meta') return respond(200, { live: true });
    if (p === '/api/graph') return srv.graph ? respond(200, srv.graph) : respond(404, { error: 'no graph yet' });
    if (p === '/api/roles') return respond(200, srv.roles);
    if (p === '/api/topk') return respond(200, srv.topk);
    if (p === '/api/frames') {
      const from = Number(u.searchParams.get('from') ?? 0);
      if (from > 0 && srv.gate) await srv.gate(from);
      if (from > 0 && srv.failFills > 0) { srv.failFills--; return respond(500, null); }
      return respond(200, srv.frames.slice(from));
    }
    return respond(404, null);
  };
  globalThis.EventSource = class {
    constructor(url) { this.url = url; this.l = {}; this.closed = false; srv.sources.push(this); }
    addEventListener(t, f) { this.l[t] = f; }
    close() { this.closed = true; }
    emit(t, d) { this.l[t]?.({ data: JSON.stringify(d) }); }
  };
  srv.hello = () => srv.sources.at(-1).emit('hello', { live: true, frames: srv.frames.length });
  return srv;
}

async function connected(srv, opts = {}) {
  const c = new DataClient({ backoff: { min: 5, max: 20 }, ...opts });
  const init = await c.init();
  const got = [];
  const status = [];
  const graphs = [];
  const roles = [];
  c.connect({
    onFrame: (f) => got.push(f.step),
    onFrames: (b) => b.forEach((f) => got.push(f.step)),
    onStatus: (s, info) => status.push([s, info]),
    onGraph: (g) => graphs.push(g),
    onRoles: (r) => roles.push(r),
  });
  return { c, init, got, status, graphs, roles };
}

test('frames overlapping a gap fill are delivered once and the counter stays aligned', async () => {
  const srv = mockServer();
  let release;
  srv.gate = () => new Promise((r) => { release = r; });
  const { c, got } = await connected(srv);
  srv.publish(false);                  // published before the stream registered: only counted in hello
  srv.hello();                         // starts a fill from 10 (blocked on the gate)
  await tick();
  srv.publish(true);                   // arrives on the stream while the fill is in flight: also in the fill
  srv.publish(true);
  release();
  await tick(20);
  assert.deepEqual(got, [10, 11, 12]);
  assert.equal(c.nFrames, srv.frames.length);
  c.close();
});

test('reconnect recovers frames published while disconnected', async () => {
  const srv = mockServer();
  const { c, got, status } = await connected(srv);
  srv.hello();
  srv.publish(true);
  await tick();
  // overlap: deliver a duplicate on the stream; it must not advance the counter
  srv.sources.at(-1).emit('frame', srv.frames.at(-1));
  assert.equal(c.nFrames, srv.frames.length);
  srv.sources.at(-1).onerror();        // drop
  srv.publish(false);
  srv.publish(false);
  await tick(30);                      // backoff (5 ms) -> new EventSource
  assert.equal(srv.sources.length, 2);
  srv.hello();
  await tick(20);
  assert.deepEqual(got, [10, 11, 12]);
  assert.equal(c.nFrames, srv.frames.length);
  assert.ok(status.some(([s]) => s === 'reconnecting'));
  c.close();
});

test('a failed gap fill is retried with backoff; stream frames are held until it succeeds', async () => {
  const srv = mockServer();
  srv.failFills = 2;
  const { c, got, status } = await connected(srv);
  srv.publish(false);                  // gap: step 10 only reachable via the fill
  srv.hello();
  await tick(1);
  srv.publish(true);                   // step 11 arrives while the fill keeps failing
  await tick(1);
  assert.deepEqual(got, [], 'nothing may be delivered out of order while the gap is open');
  await tick(80);
  assert.deepEqual(got, [10, 11]);
  assert.equal(c.nFrames, srv.frames.length);
  const degraded = status.filter(([s]) => s === 'degraded');
  assert.equal(degraded.length, 2);
  assert.equal(degraded[0][1].reason, 'gap-fill');
  assert.ok(degraded[1][1].retryIn >= degraded[0][1].retryIn, 'backoff grows');
  assert.ok(status.some(([s, i]) => s === 'live' && i.recovered));
  c.close();
});

test('hello re-fetches a missing graph and refreshes roles/topk', async () => {
  const srv = mockServer({ graph: null });
  const { c, init, graphs, roles } = await connected(srv);
  assert.equal(init.graph, null);
  srv.graph = { nodes: [{ id: 'a' }] };
  srv.hello();
  await tick(10);
  assert.equal(graphs.length, 1);
  assert.equal(graphs[0].nodes[0].id, 'a');
  assert.equal(roles.length, 1);
  assert.deepEqual(roles[0].roles, srv.roles);
  srv.hello();                         // graph unchanged: re-fetched but not delivered again
  await tick(10);
  assert.equal(graphs.length, 1);
  assert.equal(roles.length, 2);
  c.close();
});

test('reconnect re-fetches a known graph and delivers it only when it changed', async () => {
  const srv = mockServer({ graph: { nodes: [{ id: 'a' }] } });
  const { c, init, graphs } = await connected(srv);
  assert.equal(init.graph.nodes[0].id, 'a');
  srv.hello();
  await tick(10);
  assert.equal(graphs.length, 0, 'the graph from init() is not handed out twice');
  srv.sources.at(-1).onerror();        // drop; meanwhile the session marks a layer unsupported
  srv.graph = { nodes: [{ id: 'a', unsupported: true }] };
  srv.publish(false);
  await tick(30);
  srv.hello();
  await tick(20);
  assert.equal(srv.requests.filter((u) => u.startsWith('/api/graph')).length, 3);
  assert.equal(graphs.length, 1);
  assert.equal(graphs[0].nodes[0].unsupported, true);
  assert.equal(c.nFrames, srv.frames.length, 'gap fill still runs alongside');
  c.close();
});

test('token is appended to API requests and the stream URL', async () => {
  const srv = mockServer();
  const { c } = await connected(srv, { token: 't k' });
  assert.ok(srv.requests.every((u) => u.includes('token=t%20k')));
  assert.ok(srv.sources[0].url.endsWith('/api/stream?token=t%20k'));
  c.close();
});

test('nothing is delivered after close(), even when a pending fill completes', async () => {
  const srv = mockServer();
  let release;
  srv.gate = () => new Promise((r) => { release = r; });
  const { c, got } = await connected(srv);
  srv.publish(false);
  srv.hello();
  await tick();
  srv.publish(true);                   // held behind the fill
  c.close();
  release();
  await tick(20);
  assert.deepEqual(got, []);
});

test('held frames are capped; overflow is recovered by another fill pass', async () => {
  const srv = mockServer();
  let release;
  srv.gate = () => new Promise((r) => { release = r; });
  const { c, got } = await connected(srv, { heldMax: 3 });
  srv.publish(false);
  srv.hello();
  await tick();
  for (let i = 0; i < 6; i++) srv.publish(true);   // overflows the 3-frame hold
  srv.gate = null;
  release();
  await tick(30);
  assert.deepEqual(got, [10, 11, 12, 13, 14, 15, 16]);
  assert.equal(c.nFrames, srv.frames.length);
  c.close();
});

test("an 'end' event marks training finished and stops reconnecting", async () => {
  const srv = mockServer();
  const { c, status } = await connected(srv);
  srv.hello();
  await tick();
  srv.sources.at(-1).emit('end', {});
  assert.equal(status.at(-1)[0], 'ended');
  srv.sources.at(-1).onerror();        // server stopped after training
  await tick(30);
  assert.equal(srv.sources.length, 1);
  assert.ok(!status.some(([s]) => s === 'reconnecting'));
  c.close();
});

test('a hello with live=false reports ended', async () => {
  const srv = mockServer();
  const { c, status } = await connected(srv);
  srv.sources.at(-1).emit('hello', { live: false, frames: srv.frames.length });
  await tick();
  assert.equal(status.at(-1)[0], 'ended');
  c.close();
});

test('census: SSE `census` events reach onCensus, and censusSource() shares base / token / run path', async () => {
  const srv = mockServer();
  const c = new DataClient({ token: 't0', backoff: { min: 5, max: 20 } });
  await c.init();
  const seen = [];
  c.connect({ onCensus: (e) => seen.push(e) });
  srv.sources.at(-1).emit('census', { k: 3, step: 120 });
  assert.deepEqual(seen, [{ k: 3, step: 120 }]);
  const urls = [];
  globalThis.fetch = async (url) => { urls.push(url); return { ok: false, status: 404 }; };
  assert.equal(await c.censusSource().index(), null);
  assert.equal(urls[0], '/api/census?token=t0');
  const s = new DataClient({ runPath: 'runs/x/' }).censusSource();
  assert.equal(s.isStatic, true);
  await s.index();
  assert.equal(urls[1], 'runs/x/census/index.json');
  c.close();
});

test('W4 probe, Ask and annotations transports preserve token and JSON bodies', async () => {
  const calls = [];
  globalThis.fetch = async (url, options = {}) => {
    calls.push([url, options]);
    const body = url.includes('annotations') && options.method !== 'POST' ? { annotations: [{ id: 'a' }] }
      : url.includes('annotations') ? { annotation: { id: 'b' } }
        : url.includes('ask') ? { answer: 'ok', tool_calls: [], annotations: [] }
          : { input_kind: 'image' };
    return { ok: true, status: 200, url, json: async () => body };
  };
  const c = new DataClient({ token: 'secret' });
  assert.equal((await c.probeMeta()).input_kind, 'image');
  assert.deepEqual(await c.annotations(), [{ id: 'a' }]);
  assert.equal((await c.ask('why?')).answer, 'ok');
  assert.equal((await c.addAnnotation({ target: { kind: 'run' }, text: 'note' })).id, 'b');
  assert.deepEqual(calls.map((x) => x[0]), ['/api/probe/meta?token=secret', '/api/annotations?token=secret', '/api/ask?token=secret', '/api/annotations?token=secret']);
  assert.equal(JSON.parse(calls[2][1].body).question, 'why?');
});
