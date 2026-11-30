# NeuralMap

### A live 3D atlas for understanding neural networks while they train

[![CI](https://github.com/yukteswar23/NeuralMap/actions/workflows/ci.yml/badge.svg)](https://github.com/yukteswar23/NeuralMap/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-111111.svg)](LICENSE)

NeuralMap connects to a PyTorch model, streams training signals into the browser, and turns architecture, activations, gradients, attention, and neuron-level evidence into an explorable scientific view.

[Quick start](#quick-start) · [Gallery](#gallery) · [What it measures](docs/measurements.md) · [Roadmap](docs/FUTURE.md) · [Contributing](CONTRIBUTING.md)

[![NeuralMap architecture view](docs/images/atlas-chargpt.png)](docs/images/atlas-chargpt.png)

## Why NeuralMap?

- **Live:** follow forward activations and backward gradients as mini-batches train.
- **One line:** add `neuralmap.watch(model)` without editing the training loop.
- **Multimodal:** inspect vision, text, audio, tabular, and combined inputs.
- **Evidence-aware:** measured values, hypotheses, and simulations are labelled separately.
- **Replayable:** every run is saved for browser replay, queries, and publication-ready reports.

## Quick start

```bash
git clone https://github.com/yukteswar23/NeuralMap.git
cd NeuralMap
pip install -e ".[torch]"
```

Add one call after creating the model:

```python
import neuralmap

model = MyModel()
neuralmap.watch(model, open_browser=True)

# Keep the rest of your training loop unchanged.
```

Or launch an unmodified script:

```bash
neuralmap run train.py
```

Script arguments can be forwarded after `--`:

```bash
neuralmap run --every 10 train.py -- --epochs 20
```

Runs are saved under `.neuralmap/runs/` and can be reopened with `neuralmap serve`.

## Gallery

| Neuron atlas | Architecture and feature maps |
|---|---|
| [![Neuron atlas](docs/images/atlas-v2-dark.png)](docs/images/atlas-v2-dark.png) | [![MNIST architecture](docs/images/atlas-mnist.png)](docs/images/atlas-mnist.png) |
| Search, filter, pin, and compare individual units. | Follow layer activity and inspect convolutional features. |

| Light theme | Layer inspector |
|---|---|
| [![Light theme](docs/images/atlas-v2-light.png)](docs/images/atlas-v2-light.png) | [![Inspector](docs/images/inspector.png)](docs/images/inspector.png) |
| Stable projections across checkpoints. | Histograms, gradients, attention, alerts, and top inputs. |

Click any image for the full-resolution view.

## What you can inspect

| Area | Live evidence |
|---|---|
| Architecture | layers, shapes, parameters, skips, unsupported operations |
| Training health | loss, dead/saturated units, gradient norm, update ratio, alerts |
| Inputs | images, tokens, waveforms, spectrograms, and feature profiles |
| Attention | per-head patterns, entropy, diagonal/previous/first-token mass |
| Neurons | top inputs, activation history, co-firing neighbours, drift trails |
| Experiments | replay, probe census, ablation, receptive-field maps, Signal Lab |

## Try a built-in demo

```bash
neuralmap demo chargpt --open
neuralmap demo mnist --open
neuralmap demo cifar --open
```

For a no-training preview:

```bash
neuralmap synth runs/example --neurons 1000
neuralmap serve runs/example --open
```

## Scientific scope

NeuralMap is careful about what a visualization can establish:

- activation and gradient statistics are measurements on sampled batches;
- neuron roles and wiring scores are labelled hypotheses, not causal conclusions;
- simulated Signal Lab scenarios never modify or masquerade as recorded evidence;
- layers that cannot be instrumented are shown as unsupported instead of guessed.

See [measurement definitions](docs/measurements.md) and [validation notes](docs/v2-validation.md) for methodology and limitations.

## Remote and headless training

NeuralMap binds to `127.0.0.1` by default and prints an SSH tunnel command for remote machines. A browser is optional:

```bash
neuralmap run --no-browser train.py
neuralmap report .neuralmap/runs/RUN_NAME
```

Reports contain an evidence table plus PDF and PNG figures. Public-interface serving uses an access token.

## Documentation

- [Measurements and interpretation](docs/measurements.md)
- [Validation and performance notes](docs/v2-validation.md)
- [Roadmap](docs/FUTURE.md)
- [Scientific and visual credits](docs/CREDITS.md)
- [Latest development handoff](docs/PROGRESS-2026-11-30.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Project status

NeuralMap currently supports PyTorch. TensorFlow/Keras, JAX/Flax, distributed-training aggregation, and larger-scale level-of-detail rendering are planned.

## License

Released under the [MIT License](LICENSE).
