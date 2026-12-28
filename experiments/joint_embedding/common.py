"""Shared data, models and losses for the JEPA / Tiny ImageNet extension.

The autoencoder study in ../neural is only read (prepared arrays, code and
checkpoints); nothing is written there.
"""
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
GLS = ROOT / "experiments" / "neural"
AE_RUN = GLS / "runs" / "ae_baseline_20261003"
TINY = Path(os.environ.get("TINY_IMAGENET", ROOT / "data" / "tiny-imagenet-200"))
RUNS = Path(os.environ.get("GLS_RUNS", ROOT / "runs" / "joint_embedding"))
sys.path.append(str(GLS))
import models as baseline  # noqa: E402  (read-only import of the original AE code)

ARCHS = ("mlp", "cnn", "transformer")


# ---------------------------------------------------------------- data
def build_tiny_cache():
    """uint8 arrays; 50 training images per class are held out for validation."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    out = RUNS / "tiny_imagenet.npz"
    if out.exists():
        return out
    wnids = sorted((TINY / "wnids.txt").read_text().split())
    index = {w: i for i, w in enumerate(wnids)}
    load = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
    rng = np.random.default_rng(20261227)
    paths = {"train": [], "val": [], "test": []}
    labels = {"train": [], "val": [], "test": []}
    for w in wnids:
        files = sorted((TINY / "train" / w / "images").glob("*.JPEG"), key=lambda p: p.name)
        order = rng.permutation(len(files))
        for split, chosen in (("val", order[:50]), ("train", order[50:])):
            paths[split] += [files[i] for i in chosen]
            labels[split] += [index[w]] * len(chosen)
    for line in (TINY / "val" / "val_annotations.txt").read_text().splitlines():
        name, w = line.split("\t")[:2]
        paths["test"].append(TINY / "val" / "images" / name)
        labels["test"].append(index[w])
    data = {}
    with ThreadPoolExecutor(12) as pool:
        for split in paths:
            data[f"x_{split}"] = np.stack(list(pool.map(load, paths[split])))
            data[f"labels_{split}"] = np.array(labels[split], dtype=np.int64)
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez(out, **data)
    return out


class Data:
    """Whole split kept on the GPU. batch() returns model-ready float inputs."""

    def __init__(self, name, device):
        self.name = name
        path = build_tiny_cache() if name == "tiny" else GLS / "data" / "prepared" / f"{name}.npz"
        z = np.load(path)
        self.x = {s: torch.as_tensor(z[f"x_{s}"], device=device) for s in ("train", "val", "test")}
        if name == "etth1":
            raw = {s: self._summaries(z[f"x_{s}"][:, :, 6].astype(np.float64)) for s in self.x}
            mean, std = raw["train"].mean(0), raw["train"].std(0)
            self.target = {s: (raw[s] - mean) / std for s in raw}
            self.labels = None
        else:
            self.labels = {s: z[f"labels_{s}"] for s in self.x}
            k = 200 if name == "tiny" else 10
            self.target = {s: np.eye(k)[self.labels[s]] for s in self.x}

    @staticmethod
    def _summaries(ot):
        t = np.arange(ot.shape[1]) - (ot.shape[1] - 1) / 2
        slope = (ot - ot.mean(1, keepdims=True)) @ t / (t @ t)
        return np.stack([ot[:, -1], ot.mean(1), slope], axis=1)

    def batch(self, split, idx):
        x = self.x[split][idx]
        return x.float().div_(255.0) if self.name == "tiny" else x


# ---------------------------------------------------------------- Tiny ImageNet models
class TinyMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(12288, 192), nn.GELU(),
                                 nn.Linear(192, 192), nn.GELU(), nn.Linear(192, d))

    def forward(self, x):
        return self.net(x - 0.5)


class TinyCNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        layers, previous = [], 3
        for channels in (64, 128, 256, 256):
            layers += [nn.Conv2d(previous, channels, 3, 2, 1), nn.GroupNorm(8, channels), nn.GELU()]
            previous = channels
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(4096, 352), nn.GELU(), nn.Linear(352, d))

    def forward(self, x):
        return self.net(x - 0.5)


class TinyViT(nn.Module):
    def __init__(self, d, width=192, depth=8):
        super().__init__()
        self.patch = nn.Conv2d(3, width, 8, 8)
        self.position = nn.Parameter(torch.zeros(1, 64, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(width, 4, 2 * width, 0.0, "gelu",
                                     batch_first=True, norm_first=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, d)

    def forward(self, x):
        h = self.patch(x - 0.5).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            h = block(h)
        return self.out(self.norm(h).mean(1))


class TinyDecoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 256 * 4 * 4)
        layers = []
        for a, b in ((256, 128), (128, 64), (64, 32)):
            layers += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.GELU()]
        layers += [nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 256, 4, 4))


def encoder(dataset, arch, d):
    if dataset == "tiny":
        return {"mlp": TinyMLP, "cnn": TinyCNN, "transformer": TinyViT}[arch](d)
    return baseline.build_model(dataset, arch, d).encoder


def decoder(dataset, d):
    return TinyDecoder(d) if dataset == "tiny" else baseline.LatentOnlyDecoder(dataset, d)


# ---------------------------------------------------------------- masked-context objective
def mask_views(x, dataset, generator):
    """Hide one random block; return the masked input and (cx, cy, w, h)."""
    n, device = len(x), x.device
    u = torch.rand(n, 3, device=device, generator=generator)
    if dataset == "etth1":
        length = 24 + (u[:, 0] * 25).floor()
        start = (u[:, 1] * (96 - length + 1)).floor()
        t = torch.arange(96, device=device)
        hidden = (t >= start[:, None]) & (t < (start + length)[:, None])
        params = torch.stack([(start + length / 2) / 96, torch.zeros_like(start),
                              length / 96, torch.ones_like(start)], 1)
        return x.masked_fill(hidden[:, :, None], 0.0), params
    size = x.shape[-1]
    side = (size * (0.4 + 0.3 * u[:, 0])).round()
    left = (u[:, 1] * (size - side + 1)).floor()
    top = (u[:, 2] * (size - side + 1)).floor()
    r = torch.arange(size, device=device)
    cols = (r >= left[:, None]) & (r < (left + side)[:, None])
    rows = (r >= top[:, None]) & (r < (top + side)[:, None])
    hidden = rows[:, None, :, None] & cols[:, None, None, :]
    params = torch.stack([(left + side / 2) / size, (top + side / 2) / size, side / size, side / size], 1)
    return x.masked_fill(hidden, 0.5 if dataset == "tiny" else 0.0), params


def predictor(d):
    return nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, d))


def sigreg(z, projections=256):
    """Epps-Pulley statistic on random 1-D projections (LeJEPA form), scaled by N."""
    z = z.float()
    a = torch.randn(z.shape[1], projections, device=z.device)
    a = a / a.norm(dim=0)
    t = torch.linspace(0, 3, 17, device=z.device)
    xt = (z @ a)[:, :, None] * t
    normal = torch.exp(-t * t / 2)
    error = (xt.cos().mean(0) - normal).square() + xt.sin().mean(0).square()
    return 2 * torch.trapezoid(error * normal, t, dim=1).mean() * len(z)


@torch.no_grad()
def encode(model, data, split, size=1024):
    model.eval()
    n = len(data.x[split])
    device = data.x[split].device
    return torch.cat([model(data.batch(split, torch.arange(i, min(i + size, n), device=device))).float()
                      for i in range(0, n, size)])


def effective_rank(z):
    z = z.double()
    z = z - z.mean(0)
    values = torch.linalg.eigvalsh(z.T @ z / len(z)).clamp_min(0)
    p = values / values.sum()
    return float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))


def warmup_cosine(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
