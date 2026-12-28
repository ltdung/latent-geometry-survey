"""Adds Tiny ImageNet to decoded images, affine/Procrustes heatmaps, code spectra,
reader corrections and three supplement tables. Needs the trained joint-embedding
runs, and for the MNIST images the examples saved by experiments/neural/train.py.
Figures are written to runs/paper_figures/, tables to results/paper_tables/."""
import csv
import json
import os
import sys
from itertools import permutations
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "joint_embedding"))
from common import ARCHS, RUNS, Data, decoder, encode, encoder
from evaluate import affine_map, fit_reader, procrustes

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS, RESULTS = ROOT / "experiments", ROOT / "results"
OUT = RESULTS / "joint_embedding"
FIGURES = ROOT / "runs" / "paper_figures"
TABLES = RESULTS / "paper_tables"
DIMS, SEEDS, GLS_SEEDS = (32, 128), (11, 23, 37), (11, 23, 37, 51, 71)
PAIRS = list(permutations(ARCHS, 2))
LABEL = {"mlp": "MLP", "cnn": "CNN", "transformer": "Transformer"}
SHORT = {"mlp": "M", "cnn": "C", "transformer": "T"}
MAPS = ("raw", "orthogonal", "affine", "shuffled", "constant")
NAMES = ("Raw", "Orthogonal", "Affine", "Shuffled", "Constant")
BLUE, RED, TEAL, GRAY, INK = "#0F4D92", "#AE3F36", "#097265", "#536275", "#17293d"


def style(size):
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": size, "axes.titlesize": size + 1, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK,
                         "text.color": INK, "axes.edgecolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "pdf.fonttype": 42})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", dpi=320, bbox_inches="tight", pad_inches=0.06,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- measurements
@torch.no_grad()
def measure():
    """One pass over the saved Tiny autoencoders."""
    device = torch.device("cuda")
    data = Data("tiny", device)
    truth, labels = data.target["test"], data.labels["test"]
    rng = np.random.default_rng(20261004)  # same pair rule as the MNIST audit
    left, right = [], []
    for same in (True, False):
        for _ in range(2500):
            i = int(rng.integers(len(truth)))
            pool = np.flatnonzero((labels == labels[i]) if same else (labels != labels[i]))
            left.append(i)
            right.append(int(rng.choice(pool[pool != i])))
    dist = lambda v: np.linalg.norm(v[left] - v[right], axis=1)
    reference = dist(truth)
    native, shared, transfers, spectra, images = [], [], [], {}, None
    for d in DIMS:
        for seed in SEEDS:
            group = RUNS / "main" / "tiny" / f"d{d}" / f"seed{seed}"
            enc, dec, codes, readers, out = {}, {}, {}, {}, {}
            for a in ARCHS:
                state = torch.load(group / f"ae_{a}" / "best.pt", map_location=device, weights_only=True)
                enc[a], dec[a] = encoder("tiny", a, d).to(device).eval(), decoder("tiny", d).to(device).eval()
                enc[a].load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
                dec[a].load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})
                codes[a] = {s: encode(enc[a], data, s).double() for s in ("train", "val", "test")}
                z = codes[a]
                readers[a] = fit_reader(z["train"], data.target["train"], z["val"], data.target["val"])
                out[a] = (z["test"] @ readers[a][0] + readers[a][1]).cpu().numpy()
                values = torch.linalg.eigvalsh(torch.cov(z["test"].T)).clamp_min(0).flip(0)
                spectra[d, seed, a] = (values / values.sum()).cpu().numpy()
                native.append(dict(d=d, mse=float(((out[a] - truth) ** 2).mean()),
                                   distance=float(np.abs(dist(out[a]) - reference).mean())))
            for i, a in enumerate(ARCHS):
                for b in ARCHS[i + 1:]:
                    across = np.linalg.norm(out[a][left] - out[b][right], axis=1)
                    shared.append(dict(d=d, disagree=float(((out[a] - out[b]) ** 2).mean()),
                                       across=float(np.abs(across - reference).mean())))
            for src, dst in PAIRS:
                zs, zd = codes[src], codes[dst]
                theta, shift = readers[dst]
                maps = {"raw": (torch.eye(d, dtype=torch.float64, device=device), 0),
                        "orthogonal": procrustes(zs["train"], zd["train"]),
                        "affine": affine_map(zs, zd)}
                gen = torch.Generator(device=device).manual_seed(seed + 900)
                perm = torch.randperm(len(zd["train"]), generator=gen, device=device)
                maps["shuffled"] = affine_map(zs, {"train": zd["train"][perm], "val": zd["val"]})
                maps["constant"] = (torch.zeros(d, d, dtype=torch.float64, device=device), zd["train"].mean(0))
                for name, (m, t) in maps.items():
                    moved = ((zs["test"] @ m + t) @ theta + shift).cpu().numpy()
                    transfers.append(dict(d=d, seed=seed, source=src, destination=dst, method=name,
                                          mse=float(((moved - truth) ** 2).mean()),
                                          native=float(((out[dst] - truth) ** 2).mean()),
                                          disagree=float(((moved - out[dst]) ** 2).mean())))
            if d == 128 and seed == SEEDS[0]:
                x = data.batch("test", torch.arange(10, device=device))
                shown = [x] + [dec[a](codes[a]["test"][:10].float()) for a in ARCHS]
                m, t = affine_map(codes["mlp"], codes["cnn"])
                shown += [dec["cnn"](codes["mlp"]["test"][:10].float()),
                          dec["cnn"]((codes["mlp"]["test"][:10] @ m + t).float())]
                images = [v.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() for v in shown]
            print("measured", d, seed, flush=True)
    constant = float(((data.target["train"].mean(0) - truth) ** 2).mean())
    return dict(native=native, shared=shared, transfers=transfers, constant=constant), spectra, images


# ---------------------------------------------------------------- figures
def digits(tiny_images):
    style(15)
    names = ["Input", "MLP", "CNN", "Transformer", "MLP to CNN, raw", "MLP to CNN, affine"]
    keys = ["input", "native_mlp", "native_cnn", "native_transformer",
            "mlp__to__cnn__identity", "mlp__to__cnn__affine"]
    fig = plt.figure(figsize=(15.4, 4.9))
    grid = fig.add_gridspec(6, 21, width_ratios=[1] * 10 + [0.22] + [1] * 10, wspace=0.05, hspace=0.07)
    with np.load(EXPERIMENTS / "neural" / "runs" / "ae_baseline_20261003" / "mnist" / "d32" / "seed11" / "examples.npz") as x:
        assert np.array_equal(x["ids"][:10].astype(int), np.arange(60000, 60010))
        mnist = [x[k][:10].reshape(10, 28, 28) for k in keys]
    for offset, images, title in ((0, mnist, "A   MNIST"), (11, tiny_images, "B   Tiny ImageNet")):
        for i in range(6):
            for j in range(10):
                ax = fig.add_subplot(grid[i, offset + j])
                ax.imshow(images[i][j], cmap="gray" if offset == 0 else None, vmin=0, vmax=1,
                          interpolation="nearest")
                ax.set_axis_off()
                if i == 0 and j == 0:
                    ax.set_title(title, loc="left", pad=8)
                if offset == 0 and j == 0:
                    ax.text(-0.2, 0.5, names[i], transform=ax.transAxes, ha="right", va="center",
                            color=BLUE if i == 5 else RED if i == 4 else INK, fontweight="bold")
    save(fig, "digits")


def paired():
    """Top row: MNIST and Tiny ImageNet (two measures each). Bottom row: ETTh1."""
    style(11)
    table = rows(RESULTS / "consolidation" / "paired.csv")
    saved = json.loads((OUT / "tiny_ae_results.json").read_text())["transfers"]
    tiny = {(r["source"], r["destination"], r["seed"]): r for r in saved if r["d"] == 32}

    def original(name, field):
        values = {(r["source"], r["destination"], int(r["seed"])): float(r[field])
                  for r in table if r["dataset"] == name and r["width"] == "32"}
        return np.array([[values[a, b, s] for s in GLS_SEEDS] for a, b in PAIRS])

    def added(field):
        return np.array([[tiny[a, b, s]["affine"][field] / tiny[a, b, s]["orthogonal"][field]
                          for s in SEEDS] for a, b in PAIRS])

    colors = ListedColormap(["#104E86", "#5696BC", "#C2E0EA", "#F4F4F4", "#F7D4C8", "#D47760", "#9C372D"])
    norm = BoundaryNorm([-10, -0.6, -0.25, -0.04, 0.04, 0.25, 0.6, 10], colors.N)
    fig = plt.figure(figsize=(12.0, 5.2))
    top, bottom = fig.subfigures(2, 1, hspace=0.0)
    upper = top.add_gridspec(1, 5, width_ratios=[5, 5, 0.9, 3.4, 3.4], wspace=0.09,
                             left=0.065, right=0.995, top=0.79, bottom=0.11)
    lower = bottom.add_gridspec(1, 3, wspace=0.06, left=0.065, right=0.995, top=0.82, bottom=0.14)
    panels = [(top, upper[0], "A   Image MSE", GLS_SEEDS, original("mnist", "cross_mse_ratio"), True),
              (top, upper[1], "B   Digit MSE", GLS_SEEDS, original("mnist", "semantic_mse_ratio"), False),
              (top, upper[3], "C   Image MSE", SEEDS, added("recon"), False),
              (top, upper[4], "D   Class MSE", SEEDS, added("mse"), False),
              (bottom, lower[0], "E   History MSE", GLS_SEEDS, original("etth1", "cross_mse_ratio"), True),
              (bottom, lower[1], "F   OT summaries MSE", GLS_SEEDS, original("etth1", "semantic_mse_ratio"), False),
              (bottom, lower[2], "G   Forecast MAE", GLS_SEEDS, original("etth1", "forecast_mae_ratio"), False)]
    for part, cell, title, seeds, data, labelled in panels:
        ax = part.add_subplot(cell)
        log = np.log2(data)
        ax.imshow(log, norm=norm, cmap=colors, aspect="auto")
        for (r, c), v in np.ndenumerate(data):
            text = f"{v:.3f}" if title[0] == "D" or f"{v:.2f}" == "1.00" else f"{v:.2f}"
            ax.text(c, r, text, ha="center", va="center", color="white" if abs(log[r, c]) >= 0.6 else "#11273C",
                    fontsize=10.6, fontweight="bold" if abs(log[r, c]) > 0.6 else "normal")
        ax.set_xticks(range(len(seeds)), seeds)
        ax.set_yticks(range(6), [f"{SHORT[a]} → {SHORT[b]}" for a, b in PAIRS] if labelled else [""] * 6)
        ax.set_xticks(np.arange(0.5, len(seeds) - 1), minor=True)
        ax.set_yticks(np.arange(0.5, 5), minor=True)
        ax.grid(which="minor", color="white", lw=1.4)
        ax.tick_params(which="both", length=0, pad=3)
        ax.set_title(title, loc="left", pad=6, fontsize=11.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    head = dict(ha="center", va="top", fontsize=12.5, fontweight="bold", color=GRAY)
    top.text(0.32, 0.99, "MNIST", **head)
    top.text(0.84, 0.99, "Tiny ImageNet", **head)
    bottom.text(0.53, 1.0, "ETTh1", **head)
    fig.text(0.53, -0.005, "Training seed", ha="center", va="top")
    fig.text(0.50, -0.06, "Below 1   /   lower with affine", color=BLUE, ha="right", va="top", fontweight="bold")
    fig.text(0.56, -0.06, "Above 1   /   lower with Procrustes", color=RED, ha="left", va="top", fontweight="bold")
    save(fig, "paired")


def spectra_figure(tiny_spectra):
    style(10.5)
    curves = rows(RESULTS / "consolidation" / "spectra.csv")
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 6.5))
    fig.subplots_adjust(hspace=0.62, wspace=0.21)
    panels = [("mnist", 8), ("mnist", 32), ("etth1", 8), ("etth1", 32), ("tiny", 32), ("tiny", 128)]
    titles = {"mnist": "MNIST", "etth1": "ETTh1", "tiny": "Tiny ImageNet"}
    for k, (name, d) in enumerate(panels):
        ax = axes.flat[k]
        ranks = np.arange(1, d + 1)
        for a, color, line in zip(ARCHS, (BLUE, RED, TEAL), ("-", "--", "-.")):
            if name == "tiny":
                traces = [tiny_spectra[d, s, a].cumsum() for s in SEEDS]
            else:
                traces = [[float(r["cumulative"]) for r in curves
                           if (r["dataset"], r["width"], r["seed"], r["encoder"]) == (name, str(d), str(s), a)]
                          for s in GLS_SEEDS]
            ax.plot(ranks, 100 * np.mean(traces, axis=0), color=color, ls=line, lw=2, label=LABEL[a])
        ax.plot(ranks, 100 * ranks / d, color=GRAY, ls=":", lw=1.55, label="Equal variance")
        ticks = {8: [1, 2, 4, 6, 8], 32: [1, 8, 16, 24, 32], 128: [1, 32, 64, 96, 128]}[d]
        ax.set(ylim=(0, 104), xlim=(1, d), yticks=[0, 50, 100], xticks=ticks)
        ax.set_title("ABCDEF"[k] + f"   {titles[name]}   /   {d} coordinates", loc="left", fontsize=11)
        ax.grid(axis="y", color="#DFE5EC", lw=0.7)
        ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(0.51, -0.02))
    fig.text(0.042, 0.50, "Cumulative variance (%)", va="center", rotation=90)
    fig.text(0.51, 0.045, "Number of leading components", ha="center")
    save(fig, "spectra")


def corrections_figure():
    style(13)
    old = rows(RESULTS / "reader_subspace" / "corrections.csv")
    saved = json.loads((OUT / "tiny_ae_results.json").read_text())["transfers"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.1)
    options = [("Affine", INK, "o"), ("Fix scores", "#144E88", "s"), ("Fix null", "#B5460A", "^")]
    for col, (name, title, widths) in enumerate((("mnist", "A   MNIST", (8, 32)), ("etth1", "B   ETTh1", (8, 32)),
                                                  ("tiny", "C   Tiny ImageNet", (32, 128)))):
        ax = axes[col]
        ax.set_title(title, loc="left", pad=10)
        ax.axhline(1, color=TEAL, ls="--", lw=1.6)
        ax.axvline(3, color="#D1DBE1", lw=1)
        ax.set(ylim=(0.74, 2.40), xlim=(-0.42, 6.42), xticks=[1, 5],
               xticklabels=[f"Width {d}" for d in widths], yticks=[0.8, 1.0, 1.4, 1.8, 2.2])
        ax.grid(axis="y", color="#DEE5EC", lw=0.6)
        ax.set_axisbelow(True)
        for j, d in enumerate(widths):
            if name == "tiny":
                group = [(r["affine"]["recon"], r["fix_scores"], r["fix_null"], r["native_recon"])
                         for r in saved if r["d"] == d]
            else:
                group = [tuple(float(r[k]) for k in ("transfer_mse", "fix_reader_mse", "fix_null_mse", "native_mse"))
                         for r in old if r["dataset"] == name and int(r["width"]) == d]
            values = np.array(group)
            assert len(values) == (18 if name == "tiny" else 30)
            for i, (_, color, mark) in enumerate(options):
                ratio = values[:, i] / values[:, 3]
                assert 0.74 < ratio.min() and ratio.max() < 2.4
                x = i + 4 * j
                ax.scatter(x + np.linspace(-0.19, 0.19, len(ratio)), ratio, s=22, alpha=0.59, marker=mark,
                           c=color, edgecolors="white", lw=0.22)
                ax.plot([x - 0.33, x + 0.33], [np.median(ratio)] * 2, c=color, lw=3.6, solid_capstyle="round")
    axes[0].set_ylabel("MSE / native MSE")
    handles = [Line2D([], [], ls="", marker=m, ms=8, color=c, label=n) for n, c, m in options]
    handles.append(Line2D([], [], color=TEAL, ls="--", lw=1.6, label="Native"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.025), ncol=4, frameon=False)
    save(fig, "reader_corrections")


# ---------------------------------------------------------------- tables
def extend(name, new_rows):
    """Replaces the Tiny ImageNet rows at the foot of a table, keeping the rest."""
    text = (TABLES / f"{name}.tex").read_text(encoding="utf8").replace("\r\n", "\n")
    head, tail = text.split("\\bottomrule")
    lines = head.rstrip("\n").split("\n")
    first = next((i for i, line in enumerate(lines) if line.startswith("Tiny ")), len(lines))
    lines = lines[:first]
    if lines[-1] == "\\addlinespace[4pt]":
        lines.pop()
    body = "".join(("\\addlinespace[4pt]\n" if r is None else " & ".join(map(str, r)) + " \\\\\n") for r in new_rows)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n\\addlinespace[4pt]\n" + body + "\\bottomrule" + tail,
                                        encoding="utf8", newline="\n")


def tables(m):
    mean = lambda items, key: float(np.mean([r[key] for r in items]))
    shared, semantic, directed = [], [], []
    for d in DIMS:
        n = [r for r in m["native"] if r["d"] == d]
        s = [r for r in m["shared"] if r["d"] == d]
        t = [r for r in m["transfers"] if r["d"] == d]
        shared.append(["Tiny", d, f"{mean(n, 'mse'):.6f}", f"{m['constant']:.6f}", f"{mean(n, 'distance'):.5f}",
                       f"{mean(s, 'disagree'):.6f}", f"{mean(s, 'across'):.5f}"])
        if semantic:
            semantic.append(None)
            directed.append(None)
        for i, (key, label) in enumerate(zip(MAPS, NAMES)):
            sub = [r for r in t if r["method"] == key]
            delta = np.array([r["mse"] - r["native"] for r in sub])
            semantic.append(["Tiny" if not i else "", d if not i else "", label, f"{mean(sub, 'mse'):.6f}",
                             f"{delta.mean():.6f}", f"{delta.min():.6f}", f"{delta.max():.6f}",
                             int((delta > 0).sum()), f"{mean(sub, 'disagree'):.6f}"])
        for i, (a, b) in enumerate(PAIRS):
            pick = {key: np.array([r["mse"] for r in t if (r["source"], r["destination"], r["method"]) == (a, b, key)])
                    for key in MAPS}
            own = np.array([r["native"] for r in t if (r["source"], r["destination"], r["method"]) == (a, b, "affine")])
            cells = []
            for diff in (pick["affine"] - own, pick["affine"] - pick["raw"], pick["affine"] - pick["orthogonal"]):
                cells += [f"{diff.mean():.6f}", int((diff > 0).sum())]
            directed.append(["Tiny" if not i else "", d if not i else "", f"{SHORT[a]}$\\to${SHORT[b]}",
                             f"{pick['affine'].mean():.6f}", *cells])
    extend("shared", shared)
    extend("semantic", semantic)
    extend("directions", directed)
    for row in shared + semantic + directed:
        print(row)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    measured, spectra, images = measure()
    (OUT / "tiny_extras.json").write_text(json.dumps(measured) + "\n")
    digits(images)
    paired()
    spectra_figure(spectra)
    corrections_figure()
    tables(measured)
