"""CPU-friendly demos: `neuralmap demo chargpt` and `neuralmap demo mnist`."""
from __future__ import annotations

import time
from pathlib import Path


def train(nm, steps: int, step_fn, keep_serving: bool = False) -> Path:
    """Run `step_fn(step) -> loss` for `steps` steps, then close the session.

    Ctrl+C stops training early but still saves the run (and keeps serving if asked).
    """
    t0, step = time.time(), 0
    try:
        for step in range(steps):
            loss = step_fn(step)
            if step % 100 == 0:
                print(f"step {step:5d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}s)", flush=True)
    except KeyboardInterrupt:
        print(f"interrupted at step {step}; saving the run.", flush=True)
    run_dir = nm.run_dir
    if keep_serving and nm.server is not None:
        nm.close(keep_serving=True)
        print("Training done; atlas still serving. Ctrl+C to stop.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            nm.server.stop()
    else:
        nm.close()
    print(f"Run saved to {run_dir}", flush=True)
    return run_dir
