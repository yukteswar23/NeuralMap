# NeuralMap

**A live 3D brain atlas of a neural network while it trains.**

NeuralMap hooks a PyTorch model, samples what every layer is doing as training runs (activations, dead and saturated units, gradient and update magnitudes, attention patterns, top-activating inputs), and draws it as an isometric tower of glowing layers in your browser. Signal pulses run down the tower on each forward pass and back up on each backward pass. Layers that fail light up red and say why. The same run can be replayed later, or rendered to publication-quality matplotlib figures with no browser at all.

![NeuralMap atlas of a character-level GPT](docs/images/atlas-chargpt.png)

## Install

```bash
pip install -e ".[torch]"        # from a clone; Python >= 3.10, PyTorch >= 2.0
```

The core package (record, replay, report, synthetic runs) needs only numpy and matplotlib. PyTorch is required only to watch a model.

## Use it in three lines

```python
import neuralmap

nm = neuralmap.watch(model)                 # serves the atlas at http://127.0.0.1:7070
for x, y in loader:
    loss = loss_fn(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    nm.step(loss=loss, inputs=x)            # after every optimiser step
nm.close()
```

`watch` samples one step in every `every` (default 10). Step 0 is always sampled. On the other steps the hooks do nothing. Each run is recorded under `.neuralmap/runs/<timestamp>-<name>/`, so it survives the process.

Useful options: `watch(model, every=10, name="exp1", serve=False, host="127.0.0.1", port=7070, token=None, open_browser=False, max_units=128, topk=8, decode=fn)`. If the port is taken, the next free one (up to +10) is used, and the URL is printed. `decode` turns one input row into a string (for example token ids to text), so the inspector can show top-activating inputs as text.

## Try it without your own model

```bash
neuralmap demo chargpt              # tiny GPT on Darwin; watch attention heads specialise
neuralmap demo mnist                # small CNN; conv feature maps and channel pillars
neuralmap demo cifar                # RGB CNN; receptive fields and colour-pattern features
neuralmap synth runs/synthetic      # a synthetic run with a dead and a vanishing-gradient layer, no torch needed
neuralmap serve runs/synthetic
```

![MNIST CNN: conv feature maps and channel pillars](docs/images/atlas-mnist.png)

The image demos download MNIST/CIFAR-10 into `./data` via torchvision when they can. Set `NEURALMAP_SYNTHETIC_MNIST=1` or `NEURALMAP_SYNTHETIC_CIFAR=1` (or run offline) to use deterministic built-in images instead.

Demo flags: `--steps`, `--every`, `--device cpu|cuda`, `--no-serve`, `--keep-serving`, `--open`. Ctrl+C during a demo stops training and still saves the run.

## v2 neuron atlas

The **Neuron atlas** tab adds a probe-conditioned census of individual channels and hidden units alongside the architecture view. It provides a stable 3D projection across checkpoints, layer and cluster filters, measured/interpolated state, top probe examples, approximate wiring, co-firing neighbours, representation-drift trails, image support boxes, annotations, and JSON/PNG export. Search for a unit as `layer:index`, click to pin it, or select its architecture layer to isolate the matching points.

The Architecture view also provides **Signal Lab ↗**, a separate retro engineering window for non-mutating simulations of the current measured frame. A calibrated input-injection deck cycles real probe images (or decoded text), scans them, and launches carriers into layer 0. The lab continuously sends activation carriers forward, gradient carriers backward, or both; exposes carrier rate, active-layer and strongest-route telemetry; keeps the run timeline available; and opens a magnified focus inset for the strongest layer. Clearly labelled browser-only what-if modes illustrate an activation surge, vanishing or exploding gradients, and a dead mid-path without modifying recorded evidence. Press `S` to pause/resume the carrier field, `T` to change theme, and `Esc` to close the lab.

| light | dark |
|---|---|
| ![Neuron atlas in the light theme](docs/images/atlas-v2-light.png) | ![Neuron atlas in the dark theme](docs/images/atlas-v2-dark.png) |

`watch` collects up to `probe_size=256` training inputs and runs a census every `census_every=25` steps. Supply `probe=` for a fixed representative batch, use `layout="landmark"` (default) or `"rsvd"`, and set `census_every=0` to disable it. Census values describe behaviour on that probe; wiring scores are magnitude heuristics, not causal evidence. Each run stores versioned, typed arrays under `census/`, plus probe images or decoded text under `probe/`.

```python
nm = neuralmap.watch(
    model,
    every=10,
    census_every=25,
    probe=validation_images,       # optional; otherwise collected from nm.step inputs
    probe_size=256,
    layout="landmark",
)
```

Read census evidence without the browser:

```bash
neuralmap query run_summary --run .neuralmap/runs/RUN_NAME
neuralmap query find_neurons --run .neuralmap/runs/RUN_NAME --arg criterion=silent
neuralmap query neuron --run .neuralmap/runs/RUN_NAME --arg neuron_id=conv1:3
neuralmap report .neuralmap/runs/RUN_NAME
```

The census HTTP API is available from the same token/Host-gated server: `GET /api/census`, `/api/census/<k>/meta`, `/api/census/<k>/<array>`, `/api/probe/meta`, `/api/probe/sheet.png`, and `/api/probe/text`. See [v2 validation and timing notes](docs/v2-validation.md) for the tested demo matrix and how overhead is measured.

## Remote machines and Claude Code (no IDE, no display)

The server binds to `127.0.0.1` by default. When it starts it prints the exact SSH tunnel command for the machine it is running on:

```text
NeuralMap atlas: http://127.0.0.1:7070/
Remote? ssh -L 7070:localhost:7070 you@gpu-box
```

Run that `ssh -L` command on your laptop, then open `http://localhost:7070`. If you bind to a public interface instead (`neuralmap serve --host 0.0.0.0`, or `watch(model, host="0.0.0.0")`), a random access token is generated and the URL includes `?token=...`. The token is then kept in an HttpOnly cookie.

You don't need a browser at all. Every run is a plain directory, so you can:

```bash
neuralmap runs                                  # list recorded runs, newest first
neuralmap serve                                 # replay the newest run
neuralmap serve .neuralmap/runs/20261121-054716-chargpt
neuralmap report .neuralmap/runs/20261121-054716-chargpt   # figures (PDF + 300 dpi PNG) + atlas.md
```

`report` writes `atlas.md`, a Markdown table with one row per layer: kind, dead fraction, gradient norm, update ratio, role and the evidence for it. Next to it are figures for loss, gradient-norm and dead-fraction heatmaps, update ratios against the typical 1e-4 to 1e-2 band, per-head attention entropy, and activation histograms. These are a good fit for agents and terminals: Claude Code can read the Markdown and look at the PNGs.

## Reading the atlas

| element | meaning |
|---|---|
| tower | one slab per layer, in forward order, input at the top |
| pillars | sampled units; height and colour show mean \|activation\| (blue low → yellow high), normalised per layer over the whole run |
| short dark stubs | dead units (never active in the sampled batch) |
| downward pulses / upward pulses | forward signal (more particles for stronger activation) / backward gradient (brightness ∝ log gradient norm) |
| rings with arcs and threads | attention heads; tiles show 16×16 attention patterns |
| tiles on conv layers | feature maps of the first sample |
| red outline | an active alert on that layer |
| dim wireframe | a layer NeuralMap could not instrument (marked "unsupported", never guessed) |

![Inspector on an attention layer](docs/images/inspector.png)

Click a layer to open the inspector. It shows activation histograms over time, dead and saturated fractions, ‖∇W‖₂, update ratio, feature maps or attention patterns, and the inputs that most activate each unit. Space plays and pauses, ← and → step, L returns to live, Esc closes the inspector.

## How roles are computed (and which are hypotheses)

Every label shows its evidence. Labels are of two kinds.

**Measured facts** (badge `MEASURED`) are threshold rules on recorded statistics:

| role / alert | rule |
|---|---|
| dead layer | more than 50% of units have max \|activation\| < 1e-6 over the batch, for 5 consecutive sampled steps |
| saturated | more than 50% of tanh/sigmoid units are at their rails (\|tanh\| > 0.97; sigmoid < 0.015 or > 0.985), for 5 consecutive sampled steps |
| gradient bottleneck | ‖∇W‖ < 1e-7, or under 1/1000 of the median across layers |
| unstable (exploding gradients) | non-finite values, or ‖∇W‖ more than 100× the median across layers |
| stalled (weights not updating) | ‖ΔW‖ / ‖W‖ < 1e-5 per step |
| loss spike | loss above the mean of the last 20 sampled losses by more than 3σ and by more than 1% of the largest loss seen |
| healthy *kind* | none of the above |

A layer with an alert is never called healthy.

**Hypotheses** (badge `HYPOTHESIS`) are interpretations of attention heads, based on where each head's attention mass goes:

| head role | rule |
|---|---|
| previous-token head | more than 40% of attention on position t−1 |
| self/current-token head | more than 50% on position t |
| attention-sink head | more than 50% on the first position |
| sharp / broad head | normalised entropy H / log S below 0.3 / above 0.9 |
| mixed head | none of the above |

An attention layer is labelled by its most common specialised head. Its evidence lists the mix of all heads, for example `4 heads: 3 mixed head, 1 previous-token head`. These labels describe behaviour on the sampled batch. They are not causal claims about what the head computes.

## Ask about a run

Install the optional Anthropic integration and provide `ANTHROPIC_API_KEY`:

```bash
pip install -e ".[torch,agent]"
neuralmap ask "Which layers show signs of saturation?" --run .neuralmap/runs/RUN_NAME
```

Ask uses the same read-only evidence tools as `neuralmap query` and returns the tool calls with their results. Its answer is instructed to cite run evidence, label census values as probe-conditioned, and describe edge scores as magnitude heuristics rather than causal evidence. The Claude Code plugin is in `claude-plugin/`.

Load the bundled Claude Code plugin from a clone with `claude --plugin-dir ./claude-plugin`. Its `/neuralmap` skill instruments a training script, queries the recorded evidence, and produces a diagnosis that keeps measurements separate from hypotheses. The command-line queries and browser atlas do not require Anthropic credentials.

When the atlas server is started with an access token, `POST /api/ask` accepts `{ "question": "..." }` and `GET /api/annotations` reads saved notes. `POST /api/annotations` appends a user note. Annotation records live in `annotations.ndjson`; revisions append a new record that supersedes the earlier note.

For a live session with a probe, `GET /api/ablate?neuron=layer:index` reports downstream activation changes when the training loop next calls `nm.step()`. With an image probe, `GET /api/erf?neuron=layer:index` returns normalized effective-receptive-field maps for the top probe samples. Pass `loss_fn=` and `probe_targets=` to `watch` to include the probe-loss change in ablation results.

## Architecture

```text
 training loop                       background worker                     browser
 ─────────────                       ─────────────────                     ───────
 model ──hooks──► TorchAdapter ──► Session.step ──queue──► Analyzer ──► Recorder ──► run dir
                 (device stats,     (every N steps)        (alerts,      (meta.json,   │
                  one host sync)                            roles,        graph.json,  │
                                                            top-k)        frames.ndjson)│
                                                               │                       ▼
                                                               └──► AtlasServer ──SSE──► three.js atlas
                                                                    (HTTP + SSE,          (store, glyphs,
                                                                     stdlib only)          flow, inspector)
                                    neuralmap report ◄── RunReader ◄── run dir ──► matplotlib figures + atlas.md
```

- **Low overhead.** Statistics are computed on the device. They are moved to the host in one batched transfer per sampled step; only the loss value, top-k sample decoding and occasional histogram re-ranging add small extra syncs. Weight snapshots for update ratios are copied asynchronously into pinned host buffers. Steps that are not sampled cost one boolean check per hook.
- **Framework-neutral protocol.** The front-end and the report only see `protocol.py` dataclasses serialised as JSON. Adapters for other frameworks plug in at that point.
- **Honest about gaps.** Layers whose hooks fail are marked unsupported. Missing, NaN and trimmed data each have their own visual state and are never drawn as zero.

## Development

```bash
pip install -e ".[torch,dev]"
python -m pytest -q
node --test tests/web/*.test.mjs    # POSIX shell glob; in PowerShell list the files
```

## Roadmap

- Keras and JAX adapters; zero-code `neuralmap run train.py`; a one-command `/neuralmap` Claude Code agent; a VS Code panel. Details and the list of missing pieces: [docs/FUTURE.md](docs/FUTURE.md).

## Acknowledgements

The original atlas direction and Signal Laboratory motion study were inspired by [@poetengineer__](https://x.com/poetengineer__/status/2123499831901745503). The neo-brutalist primary-button treatment is adapted from a Uiverse.io snippet by adamgiebl. No reference-media assets are bundled. The chargpt demo trains on the introduction to Charles Darwin's *On the Origin of Species* (1859, public domain). three.js is vendored under its MIT licence.

## License

MIT, see [LICENSE](LICENSE).
