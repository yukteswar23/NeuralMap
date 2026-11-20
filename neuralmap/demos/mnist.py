"""MNIST CNN demo. Uses torchvision MNIST when it can be downloaded, otherwise (or when
NEURALMAP_SYNTHETIC_MNIST=1) a deterministic synthetic set of ten digit-like shapes.

Usage pattern: `nm = neuralmap.watch(model, ...)`, then `nm.step(loss=..., inputs=...)` after
every optimiser step and `nm.close()` at the end.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import neuralmap


def _shape(k: int) -> torch.Tensor:
    """A 28x28 digit-like pattern for class k (rings, bars, diagonals)."""
    yy, xx = torch.meshgrid(torch.arange(28.0), torch.arange(28.0), indexing="ij")
    c = 13.5
    r = ((yy - c) ** 2 + (xx - c) ** 2).sqrt()
    ring = ((r > 7) & (r < 10)).float()
    vbar = ((xx - c).abs() < 2).float() * ((yy - c).abs() < 10).float()
    hbar = ((yy - c).abs() < 2).float() * ((xx - c).abs() < 10).float()
    span = ((yy > 4) & (yy < 24)).float()
    diag = ((yy - xx).abs() < 2).float() * span
    anti = ((yy + xx - 27).abs() < 2).float() * span
    top = ((yy - 6).abs() < 2).float() * ((xx > 6) & (xx < 22)).float()
    left = ((xx - 6).abs() < 2).float() * ((yy > 6) & (yy < 22)).float()
    dot = (r < 4).float()
    shapes = [ring, vbar, hbar, diag, anti, vbar + hbar, top + vbar, left + hbar, dot + ring, diag + anti]
    return shapes[k].clamp(0, 1)


def synthetic_mnist(n: int = 4096, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(10, (n,), generator=g)
    base = torch.stack([_shape(k) for k in range(10)])[y]
    shifts = torch.randint(-2, 3, (n, 2), generator=g).tolist()
    base = torch.stack([torch.roll(b, tuple(s), (0, 1)) for b, s in zip(base, shifts)])
    x = (base + 0.3 * torch.randn(base.shape, generator=g)).clamp(0, 1)
    return x.unsqueeze(1), y


def load_data():
    if os.environ.get("NEURALMAP_SYNTHETIC_MNIST") != "1":
        try:
            from torchvision import datasets
            ds = datasets.MNIST("./data", train=True, download=True)
            x = ds.data[:20000].float().div(255).unsqueeze(1)
            return (x - 0.1307) / 0.3081, ds.targets[:20000]
        except Exception as e:
            print(f"MNIST unavailable ({type(e).__name__}); using synthetic digits.", flush=True)
    return synthetic_mnist()


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2)  # one module per use: NeuralMap hooks are per module
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def run(steps=600, every=10, device=None, serve=True, port=7070, open_browser=False, keep_serving=False) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    x, y = load_data()
    x, y = x.to(device), y.to(device)
    model = CNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    nm = neuralmap.watch(model, every=every, name="mnist", serve=serve, port=port, open_browser=open_browser)
    t0 = time.time()
    for step in range(steps):
        ix = torch.randint(len(x), (64,), device=device)
        xb, yb = x[ix], y[ix]
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        nm.step(loss=loss, inputs=xb)
        if step % 100 == 0:
            print(f"step {step:5d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}s)", flush=True)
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
