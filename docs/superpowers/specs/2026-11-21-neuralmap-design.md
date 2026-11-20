# NeuralMap — Design Spec (v1)

Date: 2026-11-21
Status: approved

## Goal

A live, explorable 3D "brain atlas" of any neural network **while it trains**, so training stops being a black box.
One beautiful map for intuition, plus a scientific inspector that reports what each layer/neuron is doing, with evidence.

Primary user: blend of practitioners (debugging training), researchers/students (understanding learned structure), and showcase use.

Visual reference: Kat (@poetengineer__) "growing a mind" — isometric 3D, black background, primary palette, network parts as physical machinery, monospace HUD. NeuralMap uses its own visual vocabulary inspired by that aesthetic; it does not copy it.

## Usage

```python
import neuralmap
nm = neuralmap.watch(model, every=10)        # hooks model, starts server, records run
for step, (x, y) in enumerate(loader):
    loss = ...; loss.backward(); opt.step()
    nm.step(loss=loss.item(), inputs=x)       # marks step boundary, optional inputs for top-k examples
nm.close()
```

CLI:
- `neuralmap serve <run_dir> [--port 7070]` — replay a recorded run in the atlas
- `neuralmap report <run_dir> [--out DIR]` — headless matplotlib figures (PDF + 300dpi PNG) + `atlas.md`
- `neuralmap demo {chargpt,mnist}` — CPU demos

## Remote / headless operation

- Server binds `127.0.0.1` by default and prints `ssh -L <port>:localhost:<port> <user>@<host>`.
- `--host 0.0.0.0` allowed only with an auto-generated access token appended to the URL.
- Transport: stdlib `http.server` (threaded) + Server-Sent Events. No websocket dependency.
- Every run is recorded to `.neuralmap/runs/<run_id>/` and can be replayed elsewhere.
- `neuralmap report` gives full value with no browser at all.

## Architecture

```
neuralmap/
  protocol.py        dataclasses + JSON (de)serialisation: Graph, LayerNode, Edge, Frame, LayerStats, Alert
  adapters/torch.py  build Graph from nn.Module; forward/backward hooks; sampling; produces Frames
  sampling.py        deterministic neuron subset selection (<=128/layer), histogram binning
  analysis.py        health metrics, alerts, role labels with evidence, top-k activating inputs
  recorder.py        writes graph.json, frames.ndjson, topk.json, meta.json; reader for replay
  server.py          static file serving of web/ + REST (/api/graph, /api/frames?from=) + SSE (/api/stream)
  report.py          matplotlib figures + atlas.md
  cli.py             argparse entry point
  demos/             chargpt.py, mnist.py (synthetic fallback if no dataset download)
  web/               index.html, vendored three.module.js + OrbitControls, src/*.js (no build step)
tests/
```

Framework neutrality: everything downstream of an adapter consumes only `protocol` types. Keras/JAX adapters (v2) emit the same types.

### Protocol

`Graph`: `nodes: [LayerNode]`, `edges: [Edge]`, `model_name`, `framework`, `param_count`.
`LayerNode`: `id` (module path), `kind` (linear|conv|attention|embedding|norm|activation|pool|residual|other), `label`, `in_shape`, `out_shape`, `params`, `n_units` (output neurons/channels/heads), `sampled_units: [int]`, `depth` (topological index), `meta` (e.g. n_heads, kernel).
`Edge`: `src`, `dst`.
`Frame`: `step`, `t` (wallclock), `loss`, `layers: {id: LayerStats}`, `alerts: [Alert]`.
`LayerStats`: `act_mean`, `act_std`, `act_hist` (32 bins, fixed edges per layer after first frame), `dead_frac`, `sat_frac`, `unit_act` (mean |act| per sampled unit), `grad_norm`, `weight_norm`, `update_ratio` (||ΔW||/||W||), optional `feature_maps` (conv: up to 8 sampled channels, 16x16 uint8 base64), optional `attn` (attention: per-head 16x16 downsampled pattern + per-head entropy).
`Alert`: `step`, `layer`, `kind` (dead|saturated|vanishing_grad|exploding_grad|stalled|loss_spike), `message`, `evidence`.

### Graph extraction (torch)

Leaf modules (and `nn.MultiheadAttention` / modules with "attn"/"attention" in their class name treated as leaves) become nodes. Edges from a single traced forward pass: each hooked module's input tensor ids matched against prior outputs' tensor ids; fallback to registration order chain. Residual additions are detected when a module consumes a tensor produced ≥2 nodes earlier; marked as edges with `kind: "skip"`.

### Sampling / overhead

- Hooks are active only on steps where `step % every == 0`. Otherwise they return immediately.
- Stats computed on detached tensors, reduced on device, then moved to CPU as small arrays.
- Frame emission happens on a background thread (queue) for recorder + server.

### Analysis (scientific claims)

Measured (stated as facts): dead fraction (unit |act| < 1e-6 across the sample batch for ≥ K consecutive sampled steps), saturation (tanh/sigmoid |act|>0.97 or |pre-act| large), gradient norms, update ratio, attention entropy, top-k activating inputs.
Alerts: vanishing (grad_norm < 1e-7 or 1000x below median layer), exploding (> 100x median or non-finite), stalled (update_ratio < 1e-5), loss spike (> 3σ over rolling window).
Role labels: heuristic, always tagged `hypothesis` with the evidence string, e.g. attention head with low entropy and diagonal-offset mass → "previous-token head (hypothesis)".

### Web atlas

- three.js, vendored locally (offline-capable on servers). Orthographic isometric camera with orbit/zoom; second "focus" camera picture-in-picture on the selected layer.
- Palette: black `#000`, blue `#1f3bff`, yellow `#f4e409`, red `#ff2a1f`, white `#f2f2f2`, dim grey `#3a3a3a`.
- Layout: layers along a spine ordered by depth; skip edges arc around.
- Glyphs (InstancedMesh, ≤128 instances per layer): linear = pillar field (height = unit activation); conv = stacked tiles textured with live feature maps; attention = ring of head nodes with arcs (opacity = attention mass); embedding = lattice; norm = thin plate; activation/pool = small collar; other = box.
- Motion: per frame, forward particles (yellow) travel along edges; backward pulses (red) with brightness ∝ log grad_norm. Alerts make the layer outline flash.
- HUD (monospace): step, loss sparkline, throughput, alert feed. Timeline scrubber for replay/live history.
- Inspector panel (2D canvas, axes + units): activation histogram heatmap over time, dead/sat fraction, grad norm (log), update ratio, feature maps / attention patterns, top-k inputs, role label + evidence.
- Data: initial `/api/graph` + `/api/frames`, then `/api/stream` SSE in live mode.

### Report (headless)

matplotlib, consistent style, PDF + 300dpi PNG: loss curve; per-layer grad-norm heatmap (layer × step, log); dead-fraction heatmap; update-ratio curves; attention-entropy per head; final activation histograms. `atlas.md` lists each layer with stats, alerts, role label and evidence, and captions for each figure.

## Error handling

- Hook failures never crash training: caught, logged once per layer, layer marked `unsupported`.
- Port in use → try next 10 ports.
- Non-finite stats → recorded as null + exploding alert.
- Web client reconnects SSE with backoff.

## Testing

pytest: protocol round-trip; graph extraction for MLP, CNN, tiny transformer (node kinds, edges, skip detection); stats correctness on hand-constructed activations (dead/sat); alert rules; recorder write/read; server endpoints (graph, frames, SSE first event) on an ephemeral port; report generates files; demos run a few steps. Frontend: a headless smoke check that index.html and all modules load (served files 200), plus manual visual check.

## Out of scope for v1

Keras/JAX adapters, `neuralmap run` zero-code launcher, Claude Code skill/agent, CKA drift, VS Code extension, multi-GPU/distributed.
