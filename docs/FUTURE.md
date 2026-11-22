# NeuralMap — future work and missing pieces

Recorded 2026-11-22, after v2 was merged to `main` (`46324a4`). Nothing here is built yet; each item is planned for a later round.

## 1. Zero-code launcher: `neuralmap run train.py`

Today a user must edit their script (`nm = neuralmap.watch(model)`, `nm.step(...)`). Missing:

- `neuralmap run train.py [args...]` runs an unmodified training script and records it.
- Auto-detection: hook `torch.optim.Optimizer.step` (and `torch.nn.Module.__call__` / `loss.backward`) to find the model being optimised, its inputs and loss, then start `watch()` automatically with sensible defaults (census, probe from the first batches).
- Attaching to an already-running job is out of reach without code changes; document the limits (multi-model setups, custom training loops, DDP, Lightning/HF Trainer adapters).

## 2. One-command Claude Code agent: `/neuralmap`

The plugin in `claude-plugin/` (skill + `neuralmap-analyst` subagent) exists but is manual. Missing:

- A `/neuralmap` command that, given a repository: finds the training entry point, runs it under `neuralmap run`, opens/serves the atlas (with the SSH tunnel hint for remote machines), runs `neuralmap query` tools and the report, and writes an evidence-backed diagnosis.
- Optional follow-up experiments chosen by the agent (single-neuron ablation, effective receptive field) with results pinned as annotations in the atlas.
- The agent works from recorded runs today; reading and reasoning about the user's source code (architecture choices, suspicious hyper-parameters) alongside the run is not implemented.

## 3. End-to-end validation of the agent

- Install the plugin in a fresh Claude Code session (`/plugin marketplace add`), run it on a real external training repo, and record the transcript, run directory and diagnosis as a test fixture.
- Exercise `neuralmap ask` / the Ask panel against a real API key on a real run (only fake-client tests exist).

## 4. Visual fixes seen in the v2 screenshots

- The pinned-neuron dock overlaps the layer legend in the right column.
- The local wiring diagram can render as a single dot (no edges drawn for some neurons).
- The Ask panel overlaps the pinned-neuron dock.
- Review the Codex-added extras (standalone "retro signal laboratory", what-if signal scenarios, neo-brutalist buttons) for fit with the MATLAB/scientific style.

## 5. Known gaps carried over

- Firefox untested (Edge/Chromium verified).
- SSE: a slow client's dropped frames are recovered only on reconnect.
- Reusing an explicit `run_dir` mixes two runs.
- Census on transposed conv, recurrent modules and per-position conv neurons (channel × y × x) is out of scope for v2.
