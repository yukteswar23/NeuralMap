# NeuralMap v2 validation

The v2 integration pass was run on Windows, Python 3.12, CPU, using deterministic offline data where available. The three commands below completed and saved a readable census:

```powershell
$env:NEURALMAP_SYNTHETIC_MNIST='1'; python -m neuralmap demo mnist --steps 30 --every 5 --no-serve --device cpu
$env:NEURALMAP_SYNTHETIC_CIFAR='1'; python -m neuralmap demo cifar --steps 30 --every 5 --no-serve --device cpu
python -m neuralmap demo chargpt --steps 30 --every 5 --no-serve --device cpu
```

## Census timing smoke test

`overhead_pct` is census wall time divided by wall time since the previous census. These deliberately short runs use the default 25-step census interval. The step-29 row is a close-time census only five steps after step 24, so it is useful for lifecycle coverage but is not a steady-state overhead estimate.

| demo | neurons | regular census at step 24 | close-time census at step 29 | trustworthiness at step 24 |
|---|---:|---:|---:|---:|
| MNIST CNN | 410 | 0.156 s / 23.44% | 0.233 s / 71.00% | 0.957 |
| CIFAR CNN | 674 | 0.377 s / 11.23% | 0.458 s / 66.77% | 0.988 |
| CharGPT | 1,598 | 0.950 s / 25.89% | 1.032 s / 83.42% | 0.905 |

The percentages depend strongly on model-step duration, CPU/GPU, probe size, layout, and census interval. For production training, increase `census_every`, reduce `probe_size`, or set `census_every=0` when a census is not needed. The raw values for every run remain in `census/index.json` under each census entry's `timings` and `diagnostics` fields.

## Integration checks

- Python suite: 209 passed, 1 skipped after the final CIFAR and embedding-gradient regressions.
- Browser suite: 91 passed.
- 100,000-point Edge test: 957.1 ms census load, 7.6 ms orbit p95, 1.1 ms pick p95, zero console errors at DPR 1.
- Live MNIST server: census, image heat layers, support highlighting, top probe patches, Ask panel, annotations, and both themes verified with zero console errors.

These counts are from the final integration tree immediately before the release commit.
