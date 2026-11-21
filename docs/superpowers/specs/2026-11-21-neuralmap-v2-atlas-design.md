# NeuralMap v2: Neuron Atlas, Census, Image to Neurons, Agent

Date: 2026-11-21. Builds on v1 (`2026-11-21-neuralmap-design.md`, merged on `main`). Revised after a Codex adversarial review (probe contract, fingerprint definition, edge-score wording, receptive-field support, alignment diagnostics, byte budget).

## 1. Goal

Turn NeuralMap from a layer-level instrument into an atlas of **every neuron** in a network, in a MATLAB-like scientific style with a light and a dark theme:

- **Neuron atlas**: every neuron (100K+) as a dot in a rotatable 3-D `scatter3`-style box, positioned by how it responds to a fixed probe set, morphing across training; hover and click to see what each neuron is and does.
- **Architecture**: the v1 layer tower, restyled to match.
- **Neuron communication**, two measured quantities kept visibly distinct: *edge score* (who feeds whom, magnitude-based, from weights and probe activity) and *co-firing* (who responds alike on the probe set).
- **Image to neurons** for vision models: receptive-field mapping of image patches to neurons, live during training.
- **Agent**: one run-query toolset used by a Claude Code skill + subagent and by `neuralmap ask` / an Ask panel (Claude API) that can annotate the atlas with structured evidence.

Every number shown traces to a recorded measurement with a written definition (`docs/measurements.md`, §12). Everything derived from the probe set is labelled *probe-conditioned*.

## 2. Visual system

**Themes** (toggle, remembered per viewer; default light):

| token | light | dark |
|---|---|---|
| background | `#FFFFFF` | `#0A0A0A` |
| ink (text, axes, box, rims) | `#111111` | `#F2C230` (yellow) |
| secondary ink | `#5A5A5A` | `#B89A3E` |
| grid | `#E6E6E6` | `#2A2618` |
| accent / selection | `#0072BD` | `#FFE066` |
| categorical (layers) | MATLAB order `#0072BD #D95319 #EDB120 #7E2F8E #77AC30 #4DBEEE #A2142F` | MATLAB-dark variant `#4DA3FF #FF8A4D #FFD24D #C38BFF #A6E05C #7FE0FF #FF5C7A` |
| continuous | viridis (colour-blind safe) | viridis (same; lightest end on dark) |

More than 7 layers cycle colours and add a marker-shape cue; categorical colours never carry continuous values. Both themes meet WCAG AA contrast for text (yellow `#F2C230` on `#0A0A0A` ≈ 11:1). No bloom in either theme.

**Type**: mathematics and axis/tick labels in LaTeX via vendored **KaTeX** (MIT; KaTeX fonts OFL), e.g. ⟨|a|⟩, ‖∇W‖₂, ρ. UI text (tabs, buttons, cards, dialogs, menus): **Instrument Sans** (OFL, vendored woff2, weights 400/500/600). Sizes: 22 px view titles, 15 px card titles, 13 px body, 11 px minimum; checked at DPR 1 and 2.

**Points**: opaque disc with a 1 px rim in ink colour at low opacity, depth-tested, so dense regions stay legible on both backgrounds; hover = enlarged + accent ring; pinned = ink ring.

**Reports (matplotlib)**: light theme only (papers); same categorical palette; `font.family=serif` with bundled `cmr10`, `mathtext.fontset=cm`, `axes.formatter.use_mathtext=True`, box on, light grid; PDF + 300 dpi PNG.

## 3. Measurement contract: the probe set

- **Explicit probe (recommended)**: `watch(model, probe=batch_or_dataloader)` — a fixed set of inputs (e.g. a held-out batch). Saved once to `probe/` as the exact tensors fed to the model (after preprocessing), with sample ids and a SHA-256 content hash.
- **Default probe**: if no probe is given, NeuralMap accumulates the first `probe_size` (default 256) samples passed to `nm.step(inputs=...)` across the first steps, copies them to CPU once, saves and hashes them, and records that they are training inputs (possibly augmented). The UI and report show which kind of probe a run used.
- Image probes are also saved as a PNG contact sheet; token probes are decoded to text when `decode` is given.
- The probe never changes within a run; every census records the probe hash.

## 4. Neuron census (Python)

A **census** is a periodic snapshot of every covered neuron's behaviour on the probe set.

**Neuron identity and coverage.** Canonical id `"<layer_id>:<index>"`.
- Linear, Embedding, Norm, Activation: one neuron per output feature (last dim).
- Conv1d/2d (incl. grouped/depthwise): one neuron per output channel.
- Attention modules: one neuron per output feature; heads keep the v1 head view.
- Pool and shape-preserving modules: one per channel/feature.
- Not censused (listed in the UI and API with the reason): transposed conv, recurrent modules, modules with tuple/multiple tensor outputs other than the first, modules whose output has no feature axis. Reused modules are censused once per module (a note says so); tied/shared parameters are noted on both modules.

**Running a census.** Every `census_every` sampled frames (default 25) and at `close()`; `census_every=0` disables. In the training thread between steps: record every module's `training` flag, call `model.eval()`, run the probe in chunks under `torch.no_grad()` with forward hooks on covered layers, then restore each module's own flag. No gradients, optimiser state or BN running statistics are touched. Models with stateful/custom forward side effects can opt out (`census_every=0`); this is documented.

**Per-neuron statistics** (computed on device, moved to host once per chunk):
- **Fingerprint** (temporary, not stored): for each probe sample, the pair (mean over positions of *a*, max over positions of *a*) for spatial/sequence layers, or *a* itself for vector outputs. Shape (N, P) or (N, 2P). Used only for layout and clustering; the geometry is therefore "similarity of probe responses under these statistics".
- `mean_abs` = mean |a| over probe samples and positions; `silent` = max |a| < 1e-6 over the probe (displayed as "silent on probe", not "dead"); `sat` = tanh/sigmoid rail fraction as in v1.
- `grad` = ‖∂L/∂W[i]‖₂ of the neuron's own weight slice (Linear row `W[i,:]`, conv filter `W[i,:,:,:]`, norm/embedding: the i-th weight entry/row), read from `p.grad` at census time = the most recent backward; null when grads are None or the slice mapping is unknown; flagged stale if the optimiser zeroed grads before the census.
- Top-3 probe samples by the fingerprint statistic, with argmax position → receptive-field box (images) or token window (text).
- Edge scores (§5).

**Layout** (numpy only; `umap-learn` optional):
1. z-score fingerprint rows; constant rows get `silent`/`constant` flags and are placed on an outer shell;
2. seeded randomized SVD → 32-d embedding `E32` (chunked);
3. 3-D coordinates by landmarks: 4 096 seeded landmarks, exact kNN (k = 15) among landmarks in `E32`, stress-majorisation of landmarks in 3-D, every other neuron placed at the distance-weighted mean of its 8 nearest landmarks plus small seeded jitter. `layout="umap"` uses UMAP 3-D if installed;
4. **alignment to the previous census**: trimmed orthogonal Procrustes (rotation + reflection, uniform scale) on neurons present in both, iteratively excluding the 10 % largest residuals; stored diagnostics: alignment RMS, fraction of neurons excluded, per-neuron residual. The UI can show aligned or raw coordinates; motion is described as "change in probe-response similarity, residual after alignment";
5. **provisional clusters**: k-means on `E32` (k = clamp(round(√N/8), 6, 32), seeded), matched to the previous census by Hungarian assignment on member overlap so ids persist; per cluster: stability (Jaccard with its match) and silhouette on a 2 000-neuron sample. Cluster descriptors are generated only from inspectable evidence: layer composition, activity quantiles, silent fraction (e.g. "72 % mlp.0 · upper-quartile activity"). No functional labels ("edge-like") are inferred.
6. Diagnostics stored per census: trustworthiness (k = 10, Euclidean in `E32` vs 3-D, 2 000 sampled neurons), with the value shown as a diagnostic, not a guarantee.

**Byte budget at N = 100 000 neurons** (persistent per census, little-endian):

| array | type | bytes |
|---|---|---|
| `pos` N×3 | f16 | 0.6 MB |
| `pos_raw` N×3 (unaligned) | f16 | 0.6 MB |
| `metrics` N×4 (mean_abs, grad, sat, residual) | f16 | 0.8 MB |
| `flags` N | u8 | 0.1 MB |
| `layer` N, `cluster` N | u16 | 0.4 MB |
| `index` N | u32 | 0.4 MB |
| `top` N×3 ids + `topv` N×3 | u16 + f16 | 1.2 MB |
| `box` N×3×4 (conv only, ≤ N) | u16 | ≤ 2.4 MB |
| edges in/out 3+3 per neuron, id + score | u32 + f16 | 3.6 MB |
| `e8` N×8 (approx. neighbour space) | f16 | 1.6 MB |
| **total** | | **≤ 11.7 MB** (≈ 4–6 MB gzip-served) |

Not persisted: fingerprints (51 MB at P = 256) and `E32`. Plus once per run: probe tensors (images ~P×C×H×W uint8). Default cap 20 censuses per run (≤ 235 MB at 100K neurons; proportionally less for smaller models), thinned evenly beyond the cap. Each census records timing (forward, statistics, layout, write) and overhead as % of training time.

**Provenance** in `census/index.json`: NeuralMap version, torch version, model class, parameter-count hash, probe hash and kind, seed, layout method and parameters, coverage list, timings, diagnostics.

## 5. Neuron communication

- **Edge score (who feeds whom), magnitude-based, not causal**: for a consumer neuron *i* directly fed by producer neuron *j* through a Linear weight, `s_ij = |W_ij| · mean_probe|a_j|`; through a conv weight, `s_ij = ‖W[i,j,:,:]‖₁ · mean_probe|a_j|`. It ignores sign interactions, bias, nonlinearity and normalisation, and is labelled "edge score" everywhere. Stored: top-3 incoming and top-3 outgoing per neuron with the sign of the weight. Only for producer→consumer pairs connected directly in the traced graph with a matching feature axis; otherwise "not computed".
- **Optional ablation check** (pinned neuron, live sessions): `/api/ablate` zeroes the neuron on the probe and reports the change in each downstream neuron's mean activation and in the probe loss — the causal counterpart, clearly labelled as an intervention with its baseline.
- **Co-firing**: approximate nearest neighbours in the stored 8-d space `e8` (computed in the browser), labelled "approximate co-firing neighbours (8-d embedding)" with the census trustworthiness value; exact correlations are not claimed.
- **Display without hairballs**: edges only around the hovered/pinned neuron (3 in, 3 out, up to 2 hops, curved, width ∝ score, colour by weight sign); zoomed out, cluster-to-cluster bundles (sum of edge scores) drawn only above a visible threshold slider.

## 6. Web: Neuron atlas view

- three.js `Points`, custom shader; colour by a metric selector: layer (categorical), cluster, mean |a| (probe), gradient, silent/saturated status (categorical + shape cue).
- **Semantic zoom**: far → screen-space density (viridis) + cluster descriptors; mid → points; near → points + `index` labels for the nearest neurons.
- **GPU picking** via an id render target read at 1 px; ties resolved by nearest depth; adjacency and metadata held in typed arrays indexed by neuron.
- **Hover card** (Instrument Sans + KaTeX): `neuron i · layer (kind, shape)`, cluster with stability, probe-conditioned status tag, sparkline of mean |a| across censuses, ⟨|a|⟩, ‖∇w‖₂, top probe inputs (text window or image patch), top edge-score in/out.
- **Pin (click)**: dock with plots over censuses (mean |a|, ‖∇w‖₂, silent), top inputs, local wiring diagram (2 hops), approximate co-firing neighbours, alignment residual, ablation button (live), link to the layer in Architecture.
- **Cluster cards**: size, layer composition, activity distribution, stability, representative neurons, strongest bundles.
- **Time**: shared timeline; between censuses positions ease as a visual estimate (a marker shows "interpolated"); tooltips and exports always use the nearest measured census. Snap mode, drift trails, reduced-motion support. Aligned/raw toggle.
- Layer filter/isolate, search `layer:index`, PNG screenshot, JSON export of the selection.

**Performance targets** (acceptance): on the development machine (Windows 11, AMD Radeon laptop GPU, Edge, 1600×1000 viewport, DPR 1 and 2), with 100K points: p95 frame time ≤ 20 ms while orbiting, p95 hover latency ≤ 16 ms; census arrays for one census load and render in ≤ 1.5 s on localhost. Census computation is excluded from frame budgets.

## 7. Web: Architecture view and linking

The v1 tower restyled per theme: flat-shaded slabs with ink edges (MATLAB `bar3`-like), viridis unit pillars, categorical layer colours, KaTeX labels, no bloom; thin pulses. **Linking**: one store for cursor (step), census, selected layer, selected neuron and hovered cluster. Selecting a neuron highlights its layer and pillar; selecting a layer isolates its neurons in the atlas. The v1 inspector is restyled and kept.

## 8. Image to neurons (vision; text analogue)

- **Receptive-field support**, computed by propagating per-axis (size, stride, offset) through the traced graph for supported operators: Conv/ConvTranspose excluded, Conv1d/2d, MaxPool/AvgPool, BatchNorm/LayerNorm/activations/Dropout (identity), residual `add` (union of branch supports), concatenation along channels (per-branch support). Flatten followed by Linear: support of each output feature = union of the input locations with non-zero weight (computed from the weight matrix, thresholded at 1 % of the row max). Anything else (interpolation, attention over spatial tokens, data-dependent routing) → "support not computed" for that layer and downstream. Validated against gradient-based support on small nets.
- **Census side**: each conv neuron's top-3 probe patches = argmax position → support box on the probe image.
- **Live side**: each sampled frame records sample 0 of the batch resized so the longest side is 64 px (PNG, b64) and, per conv layer, mean |a| over channels at that layer's resolution resized to 16×16.
- **Panel** (shown when inputs are images): live image with per-layer heat overlay and layer scrubber; **hover a patch** → neurons whose support covers it light up in the atlas, weighted by their probe mean |a| (stated in the legend: geometry + census statistics, not the current image's per-neuron response), with fine lines patch → clusters; **hover a neuron** → its support box plus its top probe patches. Image-tile particles flowing into clusters are decorative (labelled, togglable).
- Text models: token windows instead of patches. ViTs: patch = token position.
- Effective receptive field of a pinned neuron on demand (`/api/erf`, live sessions): gradient of the neuron's mean activation w.r.t. the probe input, averaged over top samples.

## 9. Agent

- **Toolset** `neuralmap/agent/tools.py`: pure functions over a run dir returning JSON with provenance `{census, step, field}`: `run_summary`, `list_layers`, `layer_stats`, `alerts`, `roles`, `neuron`, `cluster`, `find_neurons` (silent / most active / highest gradient / by cluster / by layer), `edges`, `census_diff`, `receptive_field`, `figures`, `measurement_definition`.
- **CLI** `neuralmap query <tool> [args] [--run DIR]` → JSON (no API key; used by Claude Code).
- **Claude Code plugin** in the repo (`claude-plugin/` with `.claude-plugin/plugin.json`, `skills/neuralmap/SKILL.md`, `agents/neuralmap-analyst.md`): instrument a training script with `watch`, run it (headless OK), query the run, read figures, write a diagnosis citing evidence. Installable via `/plugin marketplace add`.
- **Claude API**: `neuralmap ask "..." [--run]` and `/api/ask` using the Anthropic SDK tool runner over the same tools plus `annotate`. `/api/ask` exists only when `ANTHROPIC_API_KEY` is set, always requires the server token (even on loopback), Host-checked as in v1, one concurrent request per server, 20 requests/hour default limit. Optional dependency group `neuralmap[agent]`. Model id configurable; the default is taken from the claude-api reference at implementation time.
- **Annotations**: append-only `annotations.ndjson` records `{id, created, author: "agent"|"user", target: {kind, layer, neuron|cluster, census}, text, evidence: [{tool, args, census, field, value}]}`; edits append a new record superseding the old id. Drawn as attributed pins; clicking shows the evidence values.

## 10. Report additions

`neuralmap report` adds: census projections (u1–u2, u1–u3) coloured by layer and by cluster; cluster × census activity heatmap; census overhead and diagnostics (trustworthiness, alignment RMS, cluster stability); receptive-field top-patch grids for up to 6 conv neurons per layer (vision runs). `atlas.md` gains a cluster table, census provenance and the measurement definitions used.

## 11. Demos

- `demo mnist` gains census + Image to neurons; `demo cifar` (new small CNN, synthetic fallback); `demo chargpt` gains census (token windows).
- `synth --neurons 100000` writes a synthetic run with a census for torch-free demos and the scale test.

## 12. Validation and testing

- `docs/measurements.md`: one entry per metric (definition, units, probe dependence, aggregation, known failure modes), shown in the UI via "definition" links and returned by `measurement_definition`.
- **Hand-audited suite**: tiny Linear/ReLU, Conv, residual and concat networks with analytically known fingerprints, edge scores, support boxes and silent units; census must match exactly.
- Python tests: census determinism (seeded), per-module training flags restored, BN stats and grads unchanged, storage round-trip and byte budget, trimmed Procrustes recovers a known rotation with outliers, cluster matching stability, support vs gradient brute force, agent tools on synth runs, CLI JSON schemas, `/api/ask` absent without key and token-gated with it, annotation append-only semantics.
- Web: node tests for pure logic (binary decoding, interpolation flags, semantic zoom thresholds, edge selection, support-cover queries, theme tokens); headless Edge over CDP: 0 console errors in both themes, measured frame-time and hover-latency percentiles at 100K points, picking correctness, screenshots of every view in both themes inspected.
- Overhead: census overhead at defaults on the demos measured and reported (target ≤ 10 %).
- Reviews: per-task Claude review plus Codex adversarial review on census, layout, receptive fields, web atlas and agent tasks.

## 13. Out of scope (v2)

Per-position conv neurons (channel × y × x), exact all-pairs co-firing, causal circuit discovery beyond single-neuron ablation, recurrent/transposed-conv census, multi-run comparison, Keras/JAX adapters, VS Code.
