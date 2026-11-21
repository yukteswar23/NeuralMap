# NeuralMap v2 — Neuron Atlas, Census, Image→Neurons, Agent

Date: 2026-11-21. Builds on v1 (`2026-11-21-neuralmap-design.md`), which is merged on `main`.

## 1. Goal

Turn NeuralMap from a layer-level instrument into an atlas of **every neuron** in a network, drawn in a white, MATLAB-like scientific style:

- a **Neuron atlas**: every neuron (100K+) as a dot in a rotatable 3-D `scatter3`-style box, positioned by what it responds to, morphing as training proceeds; hover and click to see what each neuron is and does;
- an **Architecture** view: the v1 layer tower restyled to match;
- **neuron communication** shown two ways — *signal flow* (who drives whom, from weights × activity) and *co-firing* (who fires together, from responses to a fixed probe set);
- an **Image → neurons** panel for vision models: which image patch feeds which neurons (exact receptive fields), live during training;
- an **agent**: one run-query toolset used by a Claude Code skill + subagent and by `neuralmap ask` / an Ask panel (Claude API) that can annotate the atlas.

Success: on a 100K-neuron run the atlas renders at ≥ 50 fps on a laptop GPU, hover answers in < 1 frame, every number shown traces back to a recorded measurement, and the default census costs ≤ 10 % training overhead (measured and reported).

## 2. Visual system

- **White background** everywhere (web and report). No bloom. Thin dark axes, light-grey grids, box on, MATLAB default colour order `#0072BD #D95319 #EDB120 #7E2F8E #77AC30 #4DBEEE #A2142F` for categories (layers, series). Continuous values use a perceptually uniform, colour-blind-safe map (viridis) — MATLAB's own default `parula` is MathWorks' and is not used.
- **Type**: mathematics in LaTeX via vendored **KaTeX** (MIT, fonts OFL) — e.g. ⟨|a|⟩, ‖∇W‖₂, ρ. Axis labels and tick labels in Computer Modern (KaTeX_Main). UI text (buttons, cards, menus, dialogs): **Projekt Blackbird** if the user supplies the files and its licence allows web embedding and redistribution in the MIT repo; otherwise **Inter** (OFL). Sizes: 13 px body, 11 px minimum for any label, 15 px card titles; tested at 1× and 2× DPR.
- Points on white: opaque disc with a 1 px darker rim (shader), depth-tested, so dense regions stay legible instead of washing out; selection = black ring; hover = enlarged + ring.
- Reports (matplotlib): same palette; `font.family = serif` with bundled `cmr10`, `mathtext.fontset = cm`, `axes.formatter.use_mathtext = True`, box on, light grid. Export PDF + 300 dpi PNG as today.

## 3. Neuron census (Python)

A **census** is a periodic snapshot of every neuron's behaviour on a fixed **probe set**.

**Neuron definition.** Linear / embedding / norm / activation: one neuron per output feature (last dim). Conv: one neuron per output channel. Attention: one neuron per output feature of the attention module (heads keep their v1 head view). Pool/other: one per channel/feature when the shape allows, otherwise the layer is listed as "not censused". The census counts and lists exactly which layers are covered.

**Probe set.** The first `probe_size` (default 256) samples of the inputs passed to `nm.step(inputs=...)`, copied to CPU once and saved in the run (`probe/inputs.npz`; image probes also as a PNG atlas sheet; token probes decoded to text when `decode` is given). Users may pass `probe=` explicitly. All census results are labelled *probe-conditioned*.

**Running a census.** Every `census_every` sampled frames (default 25) and at `close()`. In the training thread, between steps: save `model.training`, set `eval()`, run the probe in chunks under `torch.no_grad()` with forward hooks on every censused layer, restore the mode. No gradients, optimiser or BN running stats are touched. Per layer and neuron, computed on device then moved to host once per chunk:

- `fp` fingerprint: response per probe sample — mean over spatial/sequence positions of the activation (signed), shape (N, P), float16, kept only in memory;
- `mean_abs`, `dead` (max |a| < 1e-6 over the probe), `sat` (tanh/sigmoid rails, as v1);
- `grad` ‖∇w_i‖₂ of the neuron's weight row/filter, from the last training step's `p.grad` (null if unavailable);
- top-3 probe samples (index + value) and, for conv / token inputs, the argmax position → receptive-field box or token window;
- signal-flow edges (§4).

**Layout.** Per census, in numpy (no new required dependency):
1. z-score each `fp` row (dead/constant rows flagged, placed on a "silent" shell);
2. randomized SVD → 32-d embedding `E` (chunked, seeded);
3. 3-D coordinates: landmark method — 4 096 seeded landmarks, exact kNN among landmarks, stress-majorisation/force layout of landmarks in 3-D, remaining neurons placed at the distance-weighted mean of their 8 nearest landmarks (kNN in `E`, chunked) plus small jitter. If `umap-learn` is installed and `layout="umap"`, UMAP 3-D is used instead;
4. **alignment**: orthogonal Procrustes (rotation + reflection + uniform scale) to the previous census on neurons present in both, so motion reflects real change;
5. **regions**: k-means on `E` (k = clamp(√N/8, 6, 32), seeded) → region id per neuron; region label = dominant layer(s) + behaviour descriptor (e.g. "mlp.0 · high activity", "conv2 · edge-like (top patches)"), marked provisional.
Neighbourhood preservation (trustworthiness on 2 000 sampled neurons) is computed and stored with each layout.

**Storage.** `census/index.json` (list of censuses: step, N, layers covered, timings, trustworthiness, probe id, layout method/seed) and per census `census/<k>/` binary little-endian arrays: `pos.f16` (N×3), `metrics.f16` (N×4: mean_abs, grad, sat, spare), `flags.u8` (dead, silent, …), `layer.u16`, `index.u32` (neuron index in layer), `region.u16`, `top.u32`/`topv.f16` (N×3 probe ids/values), `box.u16` (N×3×4 RF boxes or token windows, optional), `in.u32`/`inw.f16`, `out.u32`/`outw.f16` (N×4 edges), plus `regions.json`. ~8–10 MB per census at 100K neurons (gzip-served); default cap 40 censuses, thinned evenly beyond that. Census overhead (seconds, % of training time) is recorded and shown.

API: `watch(model, census_every=25, probe_size=256, probe=None, layout="landmark")`; `census_every=0` disables. Synthetic runs (`neuralmap synth --neurons 100000`) generate a census too, for torch-free demos and stress tests.

## 4. Neuron communication

- **Signal flow (who drives whom)** — measured: for consumer neuron *i* fed by producer neuron *j* through a known weight, contribution `c_ij = |W_ij| · mean_probe|a_j|` (Linear); for Conv, `Σ_kernel |W[i,j,:,:]| · mean|a_j|`. Stored: top-4 inputs and top-4 outputs per neuron with weights and sign of W. Only for producer→consumer pairs the graph tracer connects directly with a matching dimension; other pairs are "not computed" (never guessed).
- **Co-firing (who fires together)** — measured: correlation of z-scored fingerprints; it *is* the atlas geometry (near = fires together). On selection: 12 nearest co-firing neurons (exact, computed on demand in the browser from the 32-d `E` shipped for the selected neuron's region, or server-side).
- **Display without hairballs**: edges appear only around the hovered/pinned neuron (its 4 in, 4 out, 2 hops max, curved, width ∝ contribution, sign by colour), and, zoomed out, as **region-to-region bundles** (sum of contributions, drawn only above a visible threshold slider).

## 5. Web: Neuron atlas view

- three.js `Points` with a custom shader (disc + rim, size by zoom), positions from `pos.f16`; colour by a **metric selector**: layer (categorical), region, mean |a|, gradient, dead/saturated status (categorical with shape cue).
- **Semantic zoom**: far → screen-space density (splat to float target, viridis) with region labels; mid → points; near → points + index labels of the nearest neurons.
- **GPU picking** (id-encoded render target, read 1 px on pointer move) → hover card in < 1 frame.
- **Hover card** (UI sans + KaTeX): neuron `#i · layer (kind, shape)`, region, status tag, sparkline of mean |a| across censuses, ⟨|a|⟩, ‖∇w‖₂, top probe inputs (text window or image patch), top drivers / driven neurons.
- **Click = pin**: right dock opens the neuron panel — MATLAB-style plots over censuses (mean |a|, gradient, dead), top-activating inputs, local wiring diagram (2-hop circuit, sketch C style), co-firing neighbours, role/evidence, links to the layer in Architecture.
- **Region cards**: size, layer composition, activity distribution, representative neurons, strongest cross-region bundles.
- **Time**: shared timeline; between censuses positions interpolate (ease) with optional drift trails; a "snap" toggle shows only measured censuses. Reduced-motion respected.
- Layer filter / isolate; search by `layer:index`; screenshot (PNG) and export selection (JSON).

## 6. Web: Architecture view + linking

The v1 tower restyled: white, flat-shaded slabs with dark edges (MATLAB `bar3`-like), viridis unit pillars, MATLAB colours per layer kind, KaTeX labels, no bloom; pulses kept but thin and dark. **Linking**: one store for cursor (step), selected layer, selected neuron, hovered region. Selecting a neuron highlights its layer and unit pillar; selecting a layer isolates its neurons in the atlas. Tabs switch views without losing state; the existing inspector is restyled and stays.

## 7. Image → neurons (vision; text analogue)

- **Receptive fields**: analytic (size, stride, offset) per conv/pool layer, composed along the traced graph (kernel, stride, padding, dilation); layers after flatten see the whole image. Validated in tests against gradient-based brute force on small nets.
- **Census side**: each conv neuron's top-3 probe patches = argmax position → RF box on the probe image (stored as boxes, images stored once).
- **Live side**: each sampled frame records the first sample's image (64×64 PNG, b64) and a 16×16 response heatmap per conv layer (mean over channels).
- **Panel** (auto when inputs are images): the live image with per-layer heat overlay and layer scrubber; **hover a patch** → all neurons whose RF covers it light up in the atlas (cone through depth), weighted by census mean activity, with fine lines patch → regions; **hover a neuron** → its RF box on the image plus its top patches strip. Particles: during live play small image tiles travel from the panel into responding regions (decorative, togglable).
- Text models: the same panel shows token windows instead of patches. ViTs (tokens = patches) map patches to token positions.
- Effective (gradient) receptive field of one pinned neuron on demand (`/api/erf`, live sessions only).

## 8. Agent

- **Toolset** `neuralmap/agent/tools.py` — pure functions over a run dir returning JSON with provenance (step / census id): `run_summary`, `list_layers`, `layer_stats`, `alerts`, `roles`, `neuron`, `region`, `find_neurons` (dead / most active / highest gradient / by region / by layer), `connections`, `census_diff`, `receptive_field`, `figures`.
- **CLI** `neuralmap query <tool> [args] [--run DIR]` → JSON (no API key; this is what Claude Code uses).
- **Claude Code**: a plugin folder in the repo (`claude-plugin/` with `.claude-plugin/plugin.json`, `skills/neuralmap/SKILL.md`, `agents/neuralmap-analyst.md`). The skill: instrument a training script with `watch`, run it (remote/headless OK), query the run, read figures, write a diagnosis with evidence. Installable with `/plugin marketplace add <repo>`.
- **Claude API**: `neuralmap ask "…" [--run]` and `/api/ask` (token-protected, only when `ANTHROPIC_API_KEY` is set) using the Anthropic SDK tool runner with the same tools plus `annotate(target, text, evidence)`. Annotations are stored in `annotations.json` and drawn in the atlas as attributed pins linking to their evidence. Optional dependency group `neuralmap[agent]`. Model id configurable; default chosen at implementation time from the claude-api reference (latest capable model).

## 9. Report additions

`neuralmap report` adds census figures (consistent style): 2-D projections of the latest census (u1–u2, u1–u3) coloured by layer and by region; region × census activity heatmap; census overhead; receptive-field top-patch grids for up to 6 conv neurons per layer (vision runs). `atlas.md` gains a regions table and census summary.

## 10. Demos

- `demo mnist` (existing) gains census + Image → neurons.
- `demo cifar` (new, small CNN, synthetic fallback like mnist) for colour images.
- `synth --neurons 100000` for scale; `demo chargpt` gains census (text windows).

## 11. Testing and verification

- Python: census determinism (seeded), eval/train mode and BN stats untouched, no grad side effects, storage round-trip, layout trustworthiness ≥ 0.8 on a structured synthetic case, Procrustes alignment recovers a known rotation, RF math vs gradient brute force, signal-flow edges vs hand-computed, agent tools on synth runs, CLI JSON schemas, `/api/ask` disabled without key.
- Web: node tests for all pure logic (binary decoding, interpolation, semantic zoom thresholds, edge selection, RF cover queries); headless Edge over CDP: 0 console errors, 100K-point fps, picking correctness, screenshots of every view inspected.
- Performance budgets: atlas ≥ 50 fps at 100K points; census overhead ≤ 10 % at defaults on the demos (reported); per-census storage ≤ 12 MB at 100K.
- Reviews: per-task Claude review plus a Codex adversarial review for the census, layout and web atlas tasks.

## 12. Out of scope (v2)

Per-position conv neurons (channel × y × x), all-pairs co-firing matrices, editing models, multi-run comparison, Keras/JAX adapters, VS Code.
