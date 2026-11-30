# Scientific and visual inspirations

NeuralMap builds on ideas from interpretability research, scientific visualization, and open-source browser graphics. These projects informed the interaction and visual language; NeuralMap's measurements and implementation are its own.

## Interpretability and feature atlases

- [Feature Visualization (Distill)](https://distill.pub/2017/feature-visualization/) and [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) inspired top-activating examples, activation tiles, and the separation between measurements and interpretations.
- [OpenAI Microscope](https://openai.com/index/microscope/) inspired searchable, model-scale inspection of individual units and layers.
- [Anthropic's Mapping the Mind of a Large Language Model](https://www.anthropic.com/research/mapping-mind-language-model) inspired feature-level exploration while reinforcing that a displayed “neuron role” must not be presented as a causal fact without intervention evidence.

## Interactive machine-learning visualization

- [TensorBoard Graphs](https://www.tensorflow.org/tensorboard/graphs) inspired hierarchical architecture inspection.
- [TensorBoard Embedding Projector](https://www.tensorflow.org/tensorboard/tensorboard_projector_plugin) inspired interactive high-dimensional point clouds, search, and neighbourhood exploration.
- [CNN Explainer](https://poloclub.github.io/cnn-explainer/) inspired direct manipulation and approachable layer-by-layer visual explanations.
- [TensorFlow Playground](https://playground.tensorflow.org/) inspired immediate, browser-native feedback during training.

## Rendering and runtime foundations

- [Three.js](https://threejs.org/) provides the WebGL rendering foundation. NeuralMap follows its instancing and buffer-update patterns to keep live scenes practical on integrated graphics.
- [PyTorch hooks](https://docs.pytorch.org/docs/stable/notes/modules.html#module-hooks) and the [optimizer post-step hook API](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.register_step_post_hook.html) provide the supported interception points used by one-line tracking.
- [KaTeX](https://katex.org/) renders mathematical notation in the inspector.

## Design principles carried into NeuralMap

- Encode measured activation and gradient strength in colour, brightness, density, and motion; do not use animation as unsupported evidence.
- Keep replay deterministic: one recorded step produces one pulse event.
- Label interpolated, simulated, and measured states distinctly.
- Prefer bounded typed arrays, pooled particles, and GPU-friendly draw calls so the dashboard remains responsive while training runs on the same machine.
