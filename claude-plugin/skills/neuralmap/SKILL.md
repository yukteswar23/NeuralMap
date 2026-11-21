---
name: neuralmap
description: Inspect a NeuralMap run and write an evidence-backed diagnosis.
---

# NeuralMap run analysis

Use this workflow when a user asks what happened inside a model during a recorded NeuralMap run.

1. If the user's training script is not instrumented, add `nm = neuralmap.watch(model)` and call `nm.step(loss=loss, inputs=batch)` after each optimizer step. Close the session at the end of training.
2. Run the script and note the run directory printed by NeuralMap.
3. Query `neuralmap query run_summary --run RUN_DIR`, then inspect `alerts`, `list_layers`, and focused `find_neurons` results.
4. Read the generated `report/*.png` figures when present. Use `measurement_definition` for unfamiliar metrics.
5. Write a diagnosis with the queried values and their census/step provenance. Label census measurements as probe-conditioned. Describe edge scores as magnitude heuristics, not causal evidence.

Keep the diagnosis scoped to evidence returned by NeuralMap. State when the run does not contain the measurement needed to answer the question.
