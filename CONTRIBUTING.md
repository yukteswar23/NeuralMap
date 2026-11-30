# Contributing to NeuralMap

Thanks for helping make neural-network training easier to inspect and understand.

## Before opening an issue

- Search existing issues first.
- Use a bug report for reproducible failures and a feature request for product ideas.
- Do not post model data, access tokens, private training examples, or security reports publicly.

## Development setup

```bash
git clone https://github.com/yukteswar23/NeuralMap.git
cd NeuralMap
python -m venv .venv
pip install -e ".[torch,dev]"
```

Run the checks used by CI:

```bash
python -m pytest -q
node --test tests/web/*.test.mjs
python -m compileall -q neuralmap
```

In PowerShell, run the browser tests with:

```powershell
node --test (Get-ChildItem tests/web/*.test.mjs | ForEach-Object FullName)
```

## Pull requests

1. Create a focused branch from `main`.
2. Keep changes small enough to review and add tests for changed behaviour.
3. Preserve NeuralMap's evidence model: measurements, interpretations, and simulations must remain visibly distinct.
4. Avoid adding runtime network dependencies or large generated assets without discussion.
5. Update user-facing documentation when commands, formats, or UI behaviour change.
6. Confirm Python and browser tests pass before requesting review.

## Architecture notes

- PyTorch instrumentation belongs under `neuralmap/adapters/` or the session lifecycle.
- The browser consumes framework-neutral protocol data; avoid coupling it to PyTorch objects.
- Training must continue if NeuralMap sampling or visualization fails.
- Keep browser animation bounded through pooled objects, typed arrays, and limited per-frame allocation.

Security issues follow [SECURITY.md](SECURITY.md), not the public issue tracker.
