# NeuralMap measurement contract

Every number NeuralMap shows for a neuron, layer or census is defined here. The UI links each
metric to its entry ("definition"), the agent's `measurement_definition` tool returns it, and
reports cite it. A metric not listed here is not shown.

**Conventions.**
- A *neuron* is one output feature of a censused layer, with canonical id `"<layer_id>:<index>"`
  (spec section 4 lists coverage and what is not censused, with reasons).
- *a* is the neuron's output activation. *Positions* are spatial locations (conv) or sequence
  positions (tokens); vector outputs have one position.
- The *probe* is a fixed set of P inputs saved once per run with a SHA-256 hash (spec section 3).
  It is either an explicit held-out batch (`probe=`) or, by default, the first `probe_size`
  training inputs (possibly augmented). Every census records which.
- **Probe-conditioned** means the value is a property of the model *on this probe*, not of the
  model in general. A different probe can give a different value.
- Censuses run with `model.eval()` and `torch.no_grad()`; each module's own `training` flag is
  restored afterwards. Dropout is therefore off and BatchNorm uses running statistics.
- Stored values are float16 (`metrics`, `topv`, edge scores, `e8`, positions): relative precision
  about 1e-3, range up to 65504; larger values saturate to inf and are reported as such.

---

## fingerprint

- **Definition.** For each probe sample p: the pair (mean over positions of a, max over positions
  of a) for spatial/sequence layers, or a itself for vector outputs. A vector of length 2P or P.
- **Units.** Activation units of the layer.
- **Probe dependence.** Probe-conditioned (it *is* the probe response).
- **Aggregation.** Over positions within each sample (mean and max); not over samples.
- **Stored.** Not persisted (about 51 MB at N = 100 000, P = 256); used only for layout and
  clustering within the census, then discarded.
- **Failure modes.** Two neurons with equal mean/max per sample but different spatial patterns
  look identical. Max is sensitive to single outlier positions. Constant rows cannot be z-scored
  (flagged `constant`, placed on an outer shell).

## mean_abs

- **Definition.** mean over probe samples and positions of |a|.
- **Units.** Activation units of the layer (not comparable across layers with different scales).
- **Probe dependence.** Probe-conditioned.
- **Aggregation.** Mean over all P samples and all positions. Stored in `metrics[:, 0]`.
- **Failure modes.** Hides sparsity (a neuron firing strongly on one sample and a neuron firing
  weakly on all can have equal mean_abs). Scale depends on the layer type and any following norm.

## silent (silent on probe)

- **Definition.** max over probe samples and positions of |a| < 1e-6. Flag bit `FLAG_SILENT` (1).
  Always displayed as "silent on probe".
- **Units.** Boolean.
- **Probe dependence.** Probe-conditioned: a neuron silent on the probe may fire on other inputs.
- **Aggregation.** Max over samples and positions.
- **Failure modes.** Small probes and default (training-input) probes miss rare inputs. A neuron
  can be non-silent but constant (flag `FLAG_CONSTANT` (2): zero variance of the fingerprint),
  which is a separate flag.

## sat (saturation)

- **Definition.** For neurons whose output passes through tanh or sigmoid: fraction of probe
  activations within 0.01 of a rail (|a| > 0.99 for tanh; a < 0.01 or a > 0.99 for sigmoid), as in
  v1. Null (NaN) for other activation types.
- **Units.** Fraction in [0, 1].
- **Probe dependence.** Probe-conditioned.
- **Aggregation.** Over all samples and positions. Stored in `metrics[:, 2]`.
- **Failure modes.** Only defined for bounded activations; other saturating forms (e.g. clipped
  ReLU6) are not covered. The 0.01 threshold is a convention.

## grad

- **Definition.** ‖∂L/∂W[i]‖₂ of the neuron's own weight slice: Linear row W[i, :], conv filter
  W[i, :, :, :], norm/embedding the i-th weight entry/row. Read from `p.grad` at census time, i.e.
  from the most recent backward pass on a *training* batch.
- **Units.** Loss units per weight unit (L2 norm).
- **Probe dependence.** Not probe-conditioned: it reflects the last training batch, not the probe.
- **Aggregation.** L2 norm over the slice; no averaging over steps. Stored in `metrics[:, 1]`.
- **Failure modes.** Null (NaN) when grads are None or the slice mapping is unknown. If the
  optimiser zeroed grads before the census the value is 0 and `FLAG_GRAD_STALE` (4) is set.
  Single-batch noise; gradient accumulation and clipping change its meaning.

## top inputs

- **Definition.** The 3 probe samples with the highest fingerprint statistic (max over positions
  of a for spatial/sequence layers, a for vectors), with the argmax position of each. Stored as
  probe sample ids `top` (u16) and values `topv`.
- **Units.** Sample ids; values in activation units.
- **Probe dependence.** Probe-conditioned.
- **Aggregation.** Max over positions, then top-3 over samples.
- **Failure modes.** Ties broken by sample id. Highest activation is not "what the neuron detects";
  negative responses are not represented. Default probes may contain augmented images.

## edge score

- **Definition.** For consumer neuron i directly fed by producer neuron j: through a Linear
  weight s_ij = |W_ij| · mean_probe|a_j|; through a conv weight s_ij = ‖W[i, j, :, :]‖₁ ·
  mean_probe|a_j|. Stored: top-3 incoming (`in_id`, `in_s`) and top-3 outgoing (`out_id`,
  `out_s`) per neuron, with the sign of the weight. Called "edge score" everywhere; it is a
  magnitude heuristic for who feeds whom, not an intervention result.
- **Units.** Weight units × activation units of the producer.
- **Probe dependence.** Probe-conditioned through mean_probe|a_j|.
- **Aggregation.** mean |a_j| over samples and positions; L1 over kernel positions for conv.
- **Failure modes.** Ignores sign interactions, bias, nonlinearity and normalisation between j
  and i. Computed only for producer→consumer pairs connected directly in the traced graph with a
  matching feature axis; otherwise "not computed". The ablation check (`/api/ablate`) is the
  interventional counterpart.

## co-firing neighbours

- **Definition.** Approximate nearest neighbours of a neuron in the stored 8-d embedding `e8`
  (computed in the browser), labelled "approximate co-firing neighbours (8-d embedding)" and shown
  with the census trustworthiness.
- **Units.** Euclidean distance in `e8` (dimensionless, z-scored fingerprint space).
- **Probe dependence.** Probe-conditioned.
- **Aggregation.** None beyond the embedding.
- **Failure modes.** `e8` is a low-dimensional projection; neighbours are approximate and exact
  correlations are not claimed. Silent and constant neurons have no meaningful neighbours.

## cluster

- **Definition.** Provisional k-means cluster of the 32-d fingerprint embedding E32, k =
  clamp(round(√N / 8), 6, 32), seeded; ids matched to the previous census by Hungarian
  assignment on member overlap so they persist. Stored in `cluster`. Descriptors come only from
  inspectable evidence (layer composition, activity quantiles, silent fraction); no functional
  labels are inferred.
- **Units.** Categorical id.
- **Probe dependence.** Probe-conditioned.
- **Aggregation.** Over all censused neurons in the census.
- **Failure modes.** k-means assumes roughly spherical groups; k is a heuristic; clusters can be
  arbitrary splits of a continuum (check silhouette and stability).

## cluster stability

- **Definition.** Jaccard index between a cluster's members and its matched cluster in the
  previous census, counted over neurons present in both censuses (matched by canonical id); null
  for the first census and 0 for a cluster with no match. Silhouette (Euclidean, in E32) is the
  mean over the cluster's members in a seeded stratified sample of about 2 000 neurons (each
  cluster contributes at least min(size, 20) members) and is reported alongside.
- **Units.** Jaccard and silhouette are dimensionless ([0, 1] and [−1, 1]).
- **Probe dependence.** Probe-conditioned.
- **Aggregation.** Per cluster, between consecutive stored censuses.
- **Failure modes.** Undefined for the first census. Thinned censuses compare non-adjacent steps.
  Silhouette on a sample has sampling noise.

## trustworthiness

- **Definition.** Trustworthiness (k = 10) of the unaligned 3-D layout relative to E32,
  Euclidean, on 2 000 seeded sampled non-constant neurons (Venna and Kaski; neighbour ranks
  computed within the sample). Shown as a diagnostic, not a guarantee. The 3-D layout is 4 096
  seeded landmarks placed by unweighted SMACOF (stress majorisation, stopped when stress falls
  by less than 1e-5 relative per sweep, at most 300 sweeps), other neurons at the
  inverse-distance-weighted mean of their 8 nearest landmarks plus seeded jitter. Measured on
  this machine (8 threads, OpenBLAS): 100 000 × 64 fingerprints lay out in about 20 s.
- **Units.** Dimensionless, [0, 1] (1 = 3-D neighbourhoods contain no intruders).
- **Probe dependence.** Probe-conditioned (via the fingerprint).
- **Aggregation.** Over the sample; one value per census in `diagnostics`.
- **Failure modes.** Measures only intrusions into neighbourhoods, not missed neighbours or
  global distances; computed relative to E32, itself an approximation of the fingerprint space.

## alignment residual

- **Definition.** Per-neuron distance between its 3-D position and the previous census's
  position after trimmed orthogonal Procrustes alignment (rotation + reflection, uniform scale)
  on neurons present in both, iteratively excluding the 10 % largest residuals. Stored in
  `metrics[:, 3]`; census diagnostics also hold alignment RMS and the fraction excluded. Motion
  is described as "change in probe-response similarity, residual after alignment".
- **Units.** Layout units (dimensionless).
- **Probe dependence.** Probe-conditioned.
- **Aggregation.** Per neuron; RMS over aligned neurons.
- **Failure modes.** Zero (no previous census) for the first census; NaN for neurons without a
  counterpart in the previous census (they are transformed with the fitted alignment but not
  used to fit it, and neither are constant neurons). Layout randomness
  (landmarks, jitter) adds residual unrelated to learning. Thinned censuses compare non-adjacent
  steps.

## support box

- **Definition.** Receptive-field support of a neuron's top input: the input-space box (per top
  sample: y0, x0, y1, x1 in input pixels, `box` N×3×4 u16) covering every input position that can
  influence the neuron's output at its argmax position, propagated through the traced graph.
  Token models use a token window instead.
- **Units.** Input pixels (or tokens).
- **Probe dependence.** The box geometry is architectural; which position and sample it is drawn
  for is probe-conditioned.
- **Aggregation.** None (one box per top sample).
- **Failure modes.** Theoretical support, not effective receptive field (most of the box may have
  negligible gradient; see effective receptive field via `/api/erf`). Unknown modules break
  propagation: `FLAG_NO_SUPPORT` (8) is set and no box is stored.

## live heatmap

- **Definition.** In live sessions, the activation map a[position] of a pinned neuron on a chosen
  probe sample, shown over the input.
- **Units.** Activation units, colour-mapped with viridis.
- **Probe dependence.** Specific to one probe sample.
- **Aggregation.** None (per position).
- **Failure modes.** Upsampled to input resolution for display (nearest/bilinear), which suggests
  more spatial precision than the layer has. Uses the current weights, which may be newer than the
  displayed census.
