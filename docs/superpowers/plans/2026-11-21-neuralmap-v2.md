# NeuralMap v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the v2 neuron atlas: a per-neuron census, a 3-D atlas of every neuron with communication views, Image → neurons, light/dark MATLAB-style theming, and a Claude agent — per `docs/superpowers/specs/2026-11-21-neuralmap-v2-atlas-design.md` (the spec; read it first).

**Architecture:** Python track adds `neuralmap/census/` (pure-numpy schema, layout, support, edges), a torch census runner wired into `Session`, server endpoints, report figures and `neuralmap/agent/`. Web track adds a theme system, a census client and a WebGL point-cloud atlas linked to the restyled architecture tower. Tracks meet at the census binary format (Task P1) and the synthetic census (Task P2).

**Tech Stack:** Python ≥ 3.10, numpy, matplotlib, torch ≥ 2.0 (optional), anthropic (optional `[agent]`); vendored three.js, KaTeX, Instrument Sans; node `--test`; headless Edge over CDP.

## Global Constraints

- Branch `feat/v2` (Python track, main tree `C:/Users/ymant/Desktop/NeuralMap`); web track in worktree `C:/Users/ymant/Desktop/NeuralMap-v2web` on branch `feat/v2-web`, merged into `feat/v2` after W4.
- No new required runtime dependencies. Optional: `umap-learn` (layout="umap"), `anthropic` (extra `agent`).
- Census storage: little-endian binary arrays + JSON exactly as spec §4 table; ≤ 11.7 MB per census at N=100 000; default cap 20 censuses.
- Every metric has an entry in `docs/measurements.md`; probe-derived values are labelled "probe-conditioned"; the word "dead" is not used for probe silence ("silent on probe").
- Edge scores are never called "contribution" or "causal".
- Themes: light `#FFFFFF`/ink `#111111`/accent `#0072BD`; dark `#0A0A0A`/ink `#F2C230`/accent `#FFE066`; categorical palettes and viridis exactly as spec §2. No bloom.
- Fonts: KaTeX (vendored, MIT/OFL) for math and axis/tick labels; Instrument Sans (vendored woff2 400/500/600, OFL) for UI; min 11 px.
- Claude API default model `claude-opus-5-5`, `output_config={"effort": "medium"}` default, thinking omitted (adaptive), tool runner `client.beta.messages.tool_runner` with `@beta_tool` functions; never forced `tool_choice`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- TDD: failing test first (record RED), then GREEN; full `python -m pytest -q` and node tests (`node --test tests/web/*.test.mjs` via bash glob) green before every commit.
- Every visual task verifies in headless Edge via CDP (driver: copy `C:/Users/ymant/AppData/Local/Temp/claude/C--Users-ymant-Desktop-NeuralMap/69ee4312-8d55-4ba1-9c10-9c252d58745a/scratchpad/final/cdp3.py` into `scripts/cdp_shot.py` in Task W1), 0 console errors, screenshots in both themes inspected.

## File map

```
neuralmap/census/__init__.py      public: CensusWriter, CensusReader, run_layout
neuralmap/census/schema.py        arrays, dtypes, index.json, read/write, byte budget        (P1)
neuralmap/census/layout.py        zscore, rsvd, landmarks, stress, place, procrustes, clusters, trustworthiness (P2)
neuralmap/census/synth.py         synthetic census for synth runs (any N)                     (P2)
neuralmap/census/support.py       receptive-field support propagation over a traced graph      (P3)
neuralmap/census/edges.py         edge scores from weights + producer mean|a|                  (P3)
neuralmap/adapters/torch_census.py probe capture, eval/no_grad census forward, per-neuron stats (P4)
neuralmap/session.py              watch(..., census_every, probe, probe_size, layout)          (P4)
neuralmap/server.py               /api/census/*, /api/probe/*, /api/ablate, /api/erf, /api/ask, /api/annotations (P4, P7, P8)
neuralmap/report.py               style + census figures                                       (P5)
neuralmap/agent/tools.py          run-query toolset                                            (P6)
neuralmap/agent/ask.py            Claude tool-runner agent + annotations                       (P7)
neuralmap/cli.py                  query, ask, synth --neurons                                  (P2, P6, P7)
claude-plugin/...                 Claude Code plugin (skill + analyst agent)                   (P7)
docs/measurements.md              measurement contract                                         (P1, extended by later tasks)
neuralmap/web/vendor/katex/, neuralmap/web/fonts/   vendored                                   (W1)
neuralmap/web/src/theme.js        tokens for light/dark                                        (W1)
neuralmap/web/src/census.js       census client (binary decode, interpolation)                 (W2)
neuralmap/web/src/atlas.js        point-cloud renderer, picking, semantic zoom                 (W2)
neuralmap/web/src/atlasui.js      hover card, pin dock, wiring, clusters, bundles, search      (W3)
neuralmap/web/src/imagepanel.js   Image → neurons panel                                        (W4)
neuralmap/web/src/askpanel.js     Ask panel + annotation pins                                  (W4)
```

---

### Task P1: Census schema, storage and measurement contract

**Files:** Create `neuralmap/census/__init__.py`, `neuralmap/census/schema.py`, `docs/measurements.md`, `tests/test_census_schema.py`.

**Interfaces — Produces:**
```python
# neuralmap/census/schema.py
ARRAYS: dict[str, tuple[str, int]]   # name -> (numpy dtype str '<f2'|'<u2'|'<u4'|'u1', columns)
# exactly: pos(<f2,3) pos_raw(<f2,3) metrics(<f2,4) flags(u1,1) layer(<u2,1) cluster(<u2,1)
#          index(<u4,1) top(<u2,3) topv(<f2,3) box(<u2,12) in_id(<u4,3) in_s(<f2,3)
#          out_id(<u4,3) out_s(<f2,3) e8(<f2,8)
FLAG_SILENT, FLAG_CONSTANT, FLAG_GRAD_STALE, FLAG_NO_SUPPORT = 1, 2, 4, 8
METRIC_COLS = ("mean_abs", "grad", "sat", "residual")
@dataclass class CensusMeta: step:int; n:int; layers:list[dict]  # [{id, n, offset, kind, censused, reason}]
    clusters:list[dict]; diagnostics:dict; timings:dict; provenance:dict
class CensusWriter:
    def __init__(self, run_dir: Path, cap: int = 20): ...
    def write(self, meta: CensusMeta, arrays: dict[str, np.ndarray]) -> int   # returns census k; validates dtype/shape; atomic (tmp dir + rename); thins to cap
class CensusReader:
    def __init__(self, run_dir: Path): ...
    def index(self) -> list[dict]          # census/index.json entries (step, k, n, path, diagnostics, timings)
    def meta(self, k: int) -> dict
    def array(self, k: int, name: str) -> np.ndarray   # memory-mapped (N, cols)
    def raw_bytes(self, k: int, name: str) -> bytes
def byte_size(n: int, has_box: bool = True) -> int
```
`box` and `e8`, `in_*`/`out_*` may be absent (writer omits; reader raises KeyError; index lists present arrays).

- [ ] Step 1: tests in `tests/test_census_schema.py`: round-trip of all arrays for N=1000 (values equal, dtypes exact, files `census/<k>/<name>.bin`); wrong dtype/shape raises `ValueError`; `byte_size(100_000) <= 11.7e6`; cap thinning keeps first and last and evenly spaced (cap=3, write 7 → steps kept [s0, s3, s6]); index.json valid after a simulated crash between array write and rename (tmp dir ignored by reader).
- [ ] Step 2: run, see failures. Step 3: implement. Step 4: pass, full suite.
- [ ] Step 5: `docs/measurements.md` with entries (definition, units, probe dependence, aggregation, failure modes) for: fingerprint, mean_abs, silent, sat, grad, top inputs, edge score, co-firing neighbours, cluster, cluster stability, trustworthiness, alignment residual, support box, live heatmap.
- [ ] Step 6: commit `feat(census): binary census schema, reader/writer, measurement contract`.

### Task P2: Layout engine and synthetic census

**Files:** Create `neuralmap/census/layout.py`, `neuralmap/census/synth.py`, `tests/test_census_layout.py`; modify `neuralmap/synth.py` (call census synth), `neuralmap/cli.py` (`synth --neurons N`).

**Interfaces — Consumes:** P1 `CensusWriter`, `CensusMeta`, `ARRAYS`.
**Produces:**
```python
# neuralmap/census/layout.py   (numpy only; seeded; chunked to bound memory ~256 MB)
def zscore_rows(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]   # (Z float32, constant_mask)
def rsvd(Z, k=32, seed=0, oversample=10, iters=2) -> np.ndarray  # (N,k) float32
def landmark_layout(E, n_landmarks=4096, k=15, place_k=8, seed=0, dims=3) -> np.ndarray  # (N,3)
def procrustes_align(X, Y_prev, shared: np.ndarray, trim=0.10, iters=3) -> tuple[np.ndarray, dict]
    # returns aligned X and {"rms", "excluded_frac", "residual": per-neuron float32}
def kmeans(E, k, seed=0, iters=25) -> tuple[np.ndarray, np.ndarray]     # labels, centroids
def match_clusters(prev_labels, labels, prev_ids) -> tuple[np.ndarray, dict]  # greedy max-overlap; persistent ids + {id: jaccard}
def trustworthiness(E, X, k=10, sample=2000, seed=0) -> float
def run_layout(F, prev: dict | None, seed=0, method="landmark") -> dict
    # -> {"pos","pos_raw","cluster","e8","constant","diagnostics":{...},"clusters":[{id,size,stability,silhouette}]}
# neuralmap/census/synth.py
def synth_census(run_dir: Path, graph: dict, steps: list[int], n_per_layer: dict[str,int] | None, seed=0) -> None
```
- [ ] Step 1: tests: rsvd reconstructs a rank-5 matrix (rel. error < 1e-3); `landmark_layout` on 3 well-separated Gaussian blobs in 32-d (N=6000) gives trustworthiness ≥ 0.9 and blob membership separable (k-means ARI ≥ 0.95); `procrustes_align` recovers a known rotation+reflection+scale with 10 % outliers (RMS on inliers < 1e-3); `match_clusters` keeps ids under permutation; `run_layout` deterministic for a fixed seed; constant rows flagged and placed on the outer shell (radius > 95th percentile of others); 100K×64 run completes < 60 s on this machine (mark `@pytest.mark.slow`, skipped unless `NM_SLOW=1`, but run once and record time in report).
- [ ] Step 2–4: RED, implement, GREEN.
- [ ] Step 5: `synth_census` builds structured fingerprints per synthetic layer (layer-specific subspaces + drift over steps + a silent group in the synth "dead" layer after its onset), runs `run_layout` per census with alignment, fills metrics/top/edges/box plausibly, writes via `CensusWriter`. `neuralmap synth DIR --neurons 100000` scales layer widths so the total ≈ N. Test: `synth --neurons 5000` writes ≥ 3 censuses readable by `CensusReader`, N matches, silent flags appear only after onset.
- [ ] Step 6: commit `feat(census): numpy layout engine (rsvd, landmarks, trimmed Procrustes, clusters) and synthetic census`.
- Implementer: **Codex** (well-specified numerics); review: Claude + Codex adversarial.

### Task P3: Receptive-field support and edge scores

**Files:** Create `neuralmap/census/support.py`, `neuralmap/census/edges.py`, `tests/test_census_support.py`.

**Produces:**
```python
# support.py
@dataclass class Support: size:tuple[int,int]; stride:tuple[int,int]; offset:tuple[float,float]; exact:bool
def module_support(module) -> Support | None    # Conv1d/2d, MaxPool/AvgPool, identity-like (BN, LN, act, Dropout) ; None = unsupported
def propagate(graph: dict, modules: dict[str, "nn.Module"], input_hw: tuple[int,int]) -> dict[str, Support | str]
    # graph = v1 graph dict; residual add -> union; channel concat -> per-branch; flatten+Linear -> "weights" marker; else reason string
def box_for(sup: Support, y: int, x: int, input_hw) -> tuple[int,int,int,int]   # clipped (y0,x0,y1,x1)
def linear_after_flatten_support(W: np.ndarray, chw: tuple[int,int,int], thresh=0.01) -> np.ndarray  # (out, 4) bbox per output feature
# edges.py
def edge_scores_linear(W: np.ndarray, prod_mean_abs: np.ndarray, k=3) -> tuple[in_id, in_s, out_id, out_s]
def edge_scores_conv(W: np.ndarray, prod_mean_abs: np.ndarray, k=3) -> tuple[...]   # ||W[i,j]||_1 * mean|a_j|
```
- [ ] Tests: support for a 3-conv stack equals gradient brute force (torch autograd of a single output w.r.t. input, non-zero bbox) on 5 random positions; residual block union; maxpool stride; unsupported `F.interpolate` path → reason string; hand-computed edge scores for a 3×4 Linear and a 2×3×3×3 conv; ids sorted by |score| desc; `in_s`/`out_s` are signed: magnitude = edge score, sign = sign of the summed weight W[i,j] (conv: sign of sum over the kernel).
- [ ] RED → implement → GREEN; commit `feat(census): receptive-field support propagation and edge scores`.

### Task P4: Torch census runner, session and server endpoints

**Files:** Create `neuralmap/adapters/torch_census.py`, `tests/test_census_torch.py`; modify `neuralmap/session.py`, `neuralmap/server.py`, `neuralmap/protocol.py` (frame field `live_image`: {"png_b64", "heat": {layer: b64 16x16}}), `tests/test_server.py`.

**Consumes:** P1 writer, P2 `run_layout`, P3 support/edges, v1 `TorchAdapter.graph`.
**Produces:**
```python
class ProbeSet:  # torch_census.py
    @classmethod
    def from_inputs(cls, tensors: list, size=256) -> "ProbeSet"; kind: "explicit"|"training"; hash: str; save(run_dir)
class CensusRunner:
    def __init__(self, model, graph_fn, probe: ProbeSet, layout="landmark", seed=0, decode=None): ...
    def run(self, step: int, prev: dict | None) -> tuple[CensusMeta, dict[str, np.ndarray], dict]  # meta, arrays, state for next alignment
watch(model, ..., census_every=25, probe=None, probe_size=256, layout="landmark")
```
Server: `GET /api/census` (index), `GET /api/census/<k>/meta`, `GET /api/census/<k>/<array>` (application/octet-stream, gzip if Accept-Encoding allows), `GET /api/probe/meta`, `GET /api/probe/sheet.png`, `GET /api/probe/text`; all token/Host-gated like v1. Live: session publishes SSE `census` event `{k, step}`.
- [ ] Tests: per-module `training` flags restored (model with one submodule left in eval); BN running stats bitwise unchanged; `p.grad` unchanged; probe accumulates across steps to `probe_size`, hash stable; census on tiny MLP and CNN matches hand-audited suite values (§12: Linear/ReLU silent unit, conv support boxes, edge scores); `census_every=0` → no census dir; census at close; frames carry `live_image` for image inputs only; server endpoints return exact bytes and 404 for bad k/array names (no traversal); overhead recorded in timings.
- [ ] Commit `feat(census): torch census runner, probe set, live image heatmaps, census API`.
- Review: Claude + Codex adversarial.

### Task P5: Report restyle and census figures

**Files:** Modify `neuralmap/report.py`, `tests/test_report.py`.
- Style: `font.family=serif`, `font.serif=["cmr10"]`, `mathtext.fontset="cm"`, `axes.formatter.use_mathtext=True`, `axes.unicode_minus=False`, box on, grid `#E6E6E6`, MATLAB categorical order; PDF + 300 dpi PNG unchanged; captions in atlas.md.
- New figures (when census exists): `census_projection_u1u2`, `census_projection_u1u3` (coloured by layer; second panel by cluster; ≤ 20 000 points subsampled with fixed seed, stated in caption), `cluster_activity_heatmap` (cluster × census mean_abs, viridis), `census_diagnostics` (trustworthiness, alignment RMS, cluster stability vs step, with markers), `support_top_patches_<layer>` (vision runs: up to 6 neurons × top-3 patches with boxes). atlas.md: cluster table, census provenance, measurement definitions referenced.
- [ ] Tests: figures exist for a synth run with census, none of the new ones for a run without; fonts resolved to cmr10 (no findfont warnings with `-W error::UserWarning` on the report test); deterministic subsample.
- [ ] Commit `feat(report): Computer Modern style and census figures`. Use the `scientific-figure-making` skill if available.

### Task P6: Agent toolset and `neuralmap query`

**Files:** Create `neuralmap/agent/__init__.py`, `neuralmap/agent/tools.py`, `tests/test_agent_tools.py`; modify `neuralmap/cli.py`.
**Produces:** functions (all `(run_dir: Path, **kw) -> dict`, JSON-serialisable, every value with `provenance: {census|step, field}`): `run_summary, list_layers, layer_stats(layer, last=50), alerts(kind=None), roles(), neuron(neuron_id), cluster(cluster_id, census=-1), find_neurons(criterion in {"silent","most_active","highest_grad","layer","cluster"}, value=None, limit=20, census=-1), edges(neuron_id, hops=1), census_diff(a=-2, b=-1, top=20), receptive_field(neuron_id), figures(), measurement_definition(name)`. `TOOLS: dict[str, callable]` registry with JSON-schema-ish param docs. CLI: `neuralmap query TOOL [--run DIR] [--arg k=v ...]` prints JSON; `neuralmap query --list`.
- [ ] Tests on a synth run with census: each tool returns schema-valid JSON with provenance; bad neuron id → `{"error": ...}` exit code 2; CLI JSON parses.
- [ ] Commit `feat(agent): run-query toolset and neuralmap query CLI`.

### Task P7: `neuralmap ask`, `/api/ask`, annotations, Claude Code plugin

**Files:** Create `neuralmap/agent/ask.py`, `neuralmap/agent/annotations.py`, `claude-plugin/.claude-plugin/plugin.json`, `claude-plugin/skills/neuralmap/SKILL.md`, `claude-plugin/agents/neuralmap-analyst.md`, `tests/test_agent_ask.py`; modify `neuralmap/server.py`, `neuralmap/cli.py`, `pyproject.toml` (`agent = ["anthropic>=0.116"]`), README.
- `ask(question, run_dir, model="claude-opus-5-5", effort="medium") -> {"answer", "annotations":[...], "tool_calls":[...]}` using `anthropic.Anthropic().beta.messages.tool_runner(model=..., max_tokens=16000, output_config={"effort": effort}, tools=[...@beta_tool wrappers of TOOLS + annotate...], system=SYSTEM, messages=[...])`; iterate the runner, handle `stop_reason == "refusal"` (report it), cap 12 tool rounds. System prompt: cite evidence from tool results only; never call edge scores causal; label probe-conditioned facts.
- `annotations.py`: append-only `annotations.ndjson`, `add(target, text, evidence, author)`, `list()` (latest per id), supersede on edit.
- Server: `/api/ask` POST only when `ANTHROPIC_API_KEY` or an `ant` profile resolves (check by constructing the client lazily; absent → 404), token required always, one in flight (429 otherwise), 20/hour; `/api/annotations` GET/POST (POST token-gated).
- Plugin: SKILL.md (when to use; steps: add `nm = neuralmap.watch(model)`/`nm.step(...)` to the user's script, run it, `neuralmap query run_summary`, `alerts`, `find_neurons`, read `report/*.png`, write diagnosis with evidence) and analyst agent definition (tools: Bash, Read, Glob, Grep).
- [ ] Tests: with a fake client injected (monkeypatch `ask._client`), tool calls dispatch to TOOLS and annotations get written with evidence; refusal handled; `/api/ask` 404 without credentials, 401/403 without token, 429 on concurrent; annotations append-only semantics; plugin files are valid JSON/frontmatter.
- [ ] Commit `feat(agent): neuralmap ask, annotations API, Claude Code plugin`.

### Task P8: Live ablation and effective receptive field

**Files:** Modify `neuralmap/adapters/torch_census.py`, `neuralmap/server.py`, `neuralmap/session.py`; tests in `tests/test_census_torch.py`.
- `/api/ablate?neuron=layer:i` (live only): forward hook zeroing the neuron on the probe under no_grad/eval (flags restored), returns downstream per-layer mean |Δa| top-20 neurons and Δ probe loss if a `loss_fn(model_out, probe_targets)` was given to watch (else null). Runs in the training thread at the next `nm.step` (queued request, 10 s timeout).
- `/api/erf?neuron=layer:i` (live, image inputs): gradient of the neuron's mean activation w.r.t. probe inputs (top-3 samples), returns 32×32 normalised maps b64.
- [ ] Tests: ablation of a hand-built net matches analytic Δ; flags/BN untouched; ERF of a 1-conv net equals its kernel footprint.
- [ ] Commit `feat(census): live single-neuron ablation and effective receptive field`.

---

### Task W1: Theme system, fonts, restyle (web worktree)

**Files:** Create `neuralmap/web/vendor/katex/` (katex.min.js, katex.min.css, fonts/ woff2 only; MIT licence file), `neuralmap/web/fonts/instrument-sans/` (400/500/600 woff2 + OFL.txt), `scripts/cdp_shot.py`, `tests/web/theme.test.mjs`; modify `theme.js`, `style.css`, `index.html`, `scene.js` (remove bloom; theme-driven clear colour, materials), `glyphs.js`, `flow.js`, `charts.js` (KaTeX-style tick/axis fonts via `KaTeX_Main` font-face; ink colours from theme), `hud.js`, `timeline.js`, `inspector.js`, `tests/test_web_assets.py`.
- Obtain fonts: `npm pack katex@0.16.11` into the scratchpad and copy `dist/katex.min.js`, `katex.min.css`, `fonts/*.woff2`, `LICENSE`; Instrument Sans from the Google Fonts GitHub (`https://github.com/google/fonts/tree/main/ofl/instrumentsans`) or `npm pack @fontsource/instrument-sans` (woff2 + OFL).
- `theme.js` exports `THEMES = {light: {...}, dark: {...}}` with the spec tokens, `applyTheme(name)` (sets CSS variables, emits `theme` event), `currentTheme()`, persisted in `localStorage` under `nm.theme` (try/catch).
- Architecture restyle: flat `MeshLambertMaterial`/`MeshBasicMaterial` slabs, ink edge lines, viridis pillars, categorical layer colours, no bloom pass; thin dark (light theme) / yellow (dark theme) pulses.
- Theme toggle button in the top bar; `T` key toggles.
- [ ] Tests: theme tokens exact; contrast ratio function ≥ 4.5 for ink/background in both; asset test lists new vendored files.
- [ ] CDP: screenshots of overview + inspector in both themes; check font rendering at 11/13/15 px; 0 errors. Commit `feat(web): light/dark MATLAB-style themes, KaTeX and Instrument Sans`.

### Task W2: Census client and point-cloud atlas

**Files:** Create `neuralmap/web/src/census.js`, `neuralmap/web/src/atlas.js`, `tests/web/census.test.mjs`; modify `main.js`, `index.html` (tabs: Neuron atlas | Architecture), `data.js` (census index fetch + SSE `census` event).
**Consumes:** P1 format via `/api/census*` (develop against `python -m neuralmap synth DIR --neurons 100000` + `neuralmap serve DIR`).
**Produces (census.js):** `class CensusStore extends EventTarget { async loadIndex(); async load(k) -> CensusFrame; frameAt(stepFloat) -> {pos: Float32Array, measured: k|null, t, from, to} }`, `decodeF16(buffer) -> Float32Array`, `interpolate(a, b, t, out)`.
**atlas.js:** `class Atlas { constructor(canvas, store, theme); setMetric(name); setLayerFilter(ids|null); setMode("aligned"|"raw"); pick(x, y) -> neuronIndex|-1; on("hover"|"select", fn) }` — `THREE.Points` + `ShaderMaterial` (disc + rim, size attenuation clamped to `gl.ALIASED_POINT_SIZE_RANGE`), GPU picking via id render target (RGBA8 id encode, 1-px `readPixels`, depth tie-break), semantic zoom (density mode: additive splat into half-res float target → viridis; threshold by camera distance), MATLAB box with ticks/grid/axis labels u₁ u₂ u₃ in KaTeX font, OrbitControls.
- [ ] Node tests: f16 decode exact for known bit patterns; interpolation flags `measured` only at census steps; semantic-zoom thresholds; metric colour mapping.
- [ ] CDP perf: synth 100K, orbit for 5 s → p95 frame time ≤ 20 ms at DPR 1 (report DPR 2), hover latency p95 ≤ 16 ms, census load ≤ 1.5 s; screenshots both themes, near/mid/far zoom. Commit `feat(web): census client and 100K-point neuron atlas`.
- Implementer: Claude; second-opinion perf/shader review: **Codex**.

### Task W3: Atlas interactions and linking

**Files:** Create `neuralmap/web/src/atlasui.js`, `tests/web/atlasui.test.mjs`; modify `atlas.js`, `main.js`, `store.js` (shared selection: `selectNeuron(id)`, `hoverCluster(id)`), `scene.js` (highlight layer/pillar from neuron selection), `inspector.js`.
- Hover card, pin dock (plots over censuses with `lineChart`, top inputs, 2-hop wiring diagram as SVG, approximate co-firing neighbours from `e8` (k=12, brute force within the loaded census in a Web Worker), alignment residual, ablation button when live), cluster cards, cluster bundles with threshold slider, search `layer:index`, layer isolate, PNG screenshot, JSON export, aligned/raw toggle, "interpolated" marker, reduced motion.
- [ ] Node tests: neighbour search exact vs brute force on 5 000 points; edge selection 2-hop dedupe; bundle aggregation sums; search parser.
- [ ] CDP: hover → card values equal `/api/census` arrays for 10 random neurons; pin → dock; select layer in Architecture isolates neurons; screenshots both themes. Commit `feat(web): atlas hover/pin, wiring, clusters, bundles, linked views`.

### Task W4: Image → neurons panel and Ask panel

**Files:** Create `neuralmap/web/src/imagepanel.js`, `neuralmap/web/src/askpanel.js`, `tests/web/imagepanel.test.mjs`; modify `main.js`, `atlas.js` (highlight set + patch lines), `data.js`.
- Image panel (auto when `meta.input_kind == "image"` or frames carry `live_image`): live image + per-layer heat overlay + layer scrubber; patch hover → neurons whose support box covers the patch (from census `box` + layer support) highlighted, weighted by mean_abs, legend text per spec §8; neuron hover → box + top patches strip (crops from `/api/probe/sheet.png`); decorative tile particles toggle. Text runs: token windows from `/api/probe/text`.
- Ask panel (shown when `/api/ask` exists): question box, streamed answer text, tool-call list, annotations drawn as pins in the atlas (click → evidence values).
- [ ] Node tests: support-cover query vs brute force; crop math from sheet layout; annotation pin placement by neuron id.
- [ ] CDP with `demo mnist` (synthetic data) live + `synth`: screenshots both themes. Commit `feat(web): Image to neurons panel and Ask panel with annotations`.

### Task M: Merge, integration, docs, final review

- Merge `feat/v2-web` into `feat/v2`; run everything; `demo mnist`, `demo cifar` (create: small CNN on CIFAR-10 via torchvision, synthetic colour-blob fallback `NEURALMAP_SYNTHETIC_CIFAR=1`), `demo chargpt` with census; measure census overhead (table in report); README v2 section with screenshots (both themes), docs for census, agent, plugin install; final whole-branch review by Claude + Codex adversarial review; fix; commit `docs: v2 README; integration fixes`.

## Execution lanes

- Lane A (main tree, sequential): P1 → P2 (Codex) → P3 → P4 → {P5, P6 in parallel worktrees or sequential} → P7 → P8.
- Lane B (web worktree): W1 now (independent) → W2 after P2 lands (cherry-pick/merge P1+P2 into feat/v2-web) → W3 → W4 after P4 + P7.
- Every task: implementer → reviewer (Claude) → fix loop; Codex adversarial review on P2, P4, W2, P7, M.
