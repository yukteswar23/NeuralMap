"""CIFAR-10 CNN demo with a deterministic offline synthetic fallback."""
from __future__ import annotations

import os
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import neuralmap
from neuralmap.demos import train


def synthetic_cifar(n: int = 4096, seed: int = 0):
    """Return learnable 32x32 RGB patterns for ten classes."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(10, (n,), generator=g)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
    palette = torch.tensor([
        [0.95, 0.20, 0.15], [0.15, 0.80, 0.30], [0.15, 0.35, 0.95],
        [0.95, 0.75, 0.10], [0.70, 0.20, 0.90], [0.10, 0.80, 0.85],
        [0.95, 0.45, 0.10], [0.45, 0.25, 0.10], [0.90, 0.45, 0.70],
        [0.45, 0.50, 0.55],
    ])
    patterns = []
    for k in range(10):
        angle = k * math.pi / 10
        stripe = torch.cos((xx * math.cos(angle) + yy * math.sin(angle)) * (5 + k % 3) * math.pi)
        blob = torch.exp(-9 * ((xx - 0.45 * math.cos(2 * angle)) ** 2 + (yy - 0.45 * math.sin(2 * angle)) ** 2))
        mask = (0.28 + 0.22 * stripe + 0.50 * blob).clamp(0, 1)
        patterns.append(palette[k, :, None, None] * mask + 0.08 * (1 - mask))
    base = torch.stack(patterns)[y]
    noise = 0.10 * torch.randn(base.shape, generator=g)
    return (base + noise).clamp(0, 1), y


def load_data():
    if os.environ.get("NEURALMAP_SYNTHETIC_CIFAR") != "1":
        try:
            from torchvision import datasets
            ds = datasets.CIFAR10("./data", train=True, download=True)
            x = torch.from_numpy(ds.data[:20000]).permute(0, 3, 1, 2).float().div(255)
            y = torch.tensor(ds.targets[:20000])
            return x, y
        except Exception as exc:
            print(f"CIFAR-10 unavailable ({type(exc).__name__}); using synthetic images.", flush=True)
    return synthetic_cifar()


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 24, 3, padding=1)
        self.conv2 = nn.Conv2d(24, 48, 3, padding=1)
        self.conv3 = nn.Conv2d(48, 64, 3, padding=1)
        self.act1, self.act2, self.act3, self.act4 = nn.ReLU(), nn.ReLU(), nn.ReLU(), nn.ReLU()
        self.pool1, self.pool2, self.pool3 = nn.MaxPool2d(2), nn.MaxPool2d(2), nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        x = self.pool3(self.act3(self.conv3(x)))
        return self.fc2(self.act4(self.fc1(x.flatten(1))))


def run(steps=600, every=10, device=None, serve=True, port=7070, open_browser=False, keep_serving=False) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    x, y = load_data()
    x, y = x.to(device), y.to(device)
    model = CNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    nm = neuralmap.watch(model, every=every, name="cifar", serve=serve, port=port,
                         open_browser=open_browser, auto_step=False)

    def step_fn(_step):
        ix = torch.randint(len(x), (64,), device=device)
        xb, yb = x[ix], y[ix]
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        nm.step(loss=loss, inputs=xb)
        return loss

    return train(nm, steps, step_fn, keep_serving)
