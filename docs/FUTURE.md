# NeuralMap roadmap

This roadmap describes product gaps rather than release promises. Completed work moves out of this file so the list stays useful.

## Now

- Benchmark observer overhead across CNNs, transformers, CPU, and CUDA workloads.
- Add automated visual-regression checks for desktop and compact browser layouts.
- Introduce a public input-adapter registry for custom and ambiguous data formats.
- Harden multi-model and distributed-training discovery.
- Prevent accidental reuse of a non-empty explicit `run_dir`.

## Next

- TensorFlow/Keras and JAX/Flax adapters using the existing framework-neutral protocol.
- Rank selection and aggregation for DDP and other distributed training systems.
- Level-of-detail rendering and clustering for substantially larger neuron counts.
- Side-by-side multimodal inspection instead of selecting one primary stream.
- Multi-run comparison for architecture, activation drift, and training health.

## Research track

- Activation patching and broader causal interventions with explicit provenance.
- Stronger representation-drift measures, including CKA-style comparisons.
- Per-position convolutional units and wider recurrent/transposed-convolution support.
- Evidence-linked source-code analysis through the bundled agent workflow.

## Integration track

- Validate the Claude Code plugin end to end on external training repositories.
- Add dedicated adapters for common trainers after the core interception API stabilizes.
- Consider editor integration only after the browser and recorded-run APIs are stable.

## Current limitations

- PyTorch is the only runtime adapter.
- Chromium/Edge receive the most testing; Firefox needs a dedicated compatibility pass.
- Slow SSE clients recover missing frames on reconnect rather than continuously.
- Fused kernels may not expose internal attention weights or intermediate operations.
- Statistical neuron roles remain hypotheses until supported by causal experiments.
