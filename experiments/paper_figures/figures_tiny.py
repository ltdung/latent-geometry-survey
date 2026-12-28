"""Figures that set Tiny ImageNet beside MNIST and ETTh1: reader gain, a decoded
example and the semantic audit. Needs the trained joint-embedding runs, and for
the MNIST example the file written by experiments/reader_subspace/audit.py.
Figures are written to runs/paper_figures/."""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "joint_embedding"))
from common import RUNS, TINY, Data, decoder, encode, encoder
from evaluate import affine_map, fit_reader

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS, RESULTS = ROOT / "experiments", ROOT / "results"
OUT = RESULTS / "joint_embedding"
FIGURES = ROOT / "runs" / "paper_figures"
INK, BLUE, ORANGE, TEAL = "#162D43", "#0F4D92", "#A3451D", "#116B63"
STYLE = {8: (BLUE, "o"), 32: (ORANGE, "^"), 128: (TEAL, "s")}
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 11.5, "axes.titlesize": 12.5, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
                     "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def points():
    """(dataset, width) -> (condition numbers, affine gain / orthogonal gain)."""
    with (RESULTS / "boundary" / "map_checks.csv").open(encoding="utf8", newline="") as f:
        rows = {(r["dataset"], int(r["width"]), r["seed"], r["source"], r["destination"], r["method"]): r
                for r in csv.DictReader(f)}
    out = {}
    for key, r in rows.items():
        if key[-1] == "affine":
            other = rows[key[:-1] + ("procrustes",)]
            x, y = out.setdefault(key[:2], ([], []))
            x.append(float(r["kappa"]))
            y.append(float(r["reader_gain"]) / float(other["reader_gain"]))
    for r in json.loads((OUT / "tiny_ae_results.json").read_text())["transfers"]:
        x, y = out.setdefault(("tiny", r["d"]), ([], []))
        x.append(r["kappa"])
        y.append(r["gain_affine"] / r["gain_orthogonal"])
    return out


def reader_gain():
    data = points()
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.2), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.09)
    panels = [("mnist", "A   MNIST", (8, 32)), ("etth1", "B   ETTh1", (8, 32)),
              ("tiny", "C   Tiny ImageNet", (32, 128))]
    for ax, (name, title, widths) in zip(axes, panels):
        ax.set_title(title, loc="left", pad=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1, color=INK, lw=1, ls="--")
        for d in widths:
            x, y = data[name, d]
            assert len(x) == (18 if name == "tiny" else 30)
            assert 1 < min(x) and max(x) < 1e8 and 0.02 < min(y) and max(y) < 28
            color, mark = STYLE[d]
            ax.scatter(x, y, c=color, marker=mark, s=38, edgecolors="white", linewidths=0.55, alpha=0.86)
            print(name, d, "above the line:", sum(v > 1 for v in y), "of", len(y))
        ax.set(xlim=(1, 1e8), ylim=(0.02, 28), xticks=[1, 1e2, 1e4, 1e6, 1e8])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="x", color="#DDE5EA", lw=0.65)
        ax.set_axisbelow(True)
    axes[0].set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    axes[0].set_ylabel("Reader gain ratio")
    fig.text(0.512, -0.04, "Condition number of the affine map", ha="center")
    handles = [Line2D([], [], ls="", marker=m, color=c, ms=7, label=f"Width {d}") for d, (c, m) in STYLE.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.512, -0.09), ncol=3, frameon=False)
    save(fig, "reader_gain")


@torch.no_grad()
def tiny_example(width=128, seed=11):
    """MLP code read by the CNN decoder, as in the MNIST example. The image is the
    first test image whose class the destination reads correctly from its own code."""
    device = torch.device("cuda")
    data = Data("tiny", device)
    group = RUNS / "main" / "tiny" / f"d{width}" / f"seed{seed}"
    enc, dec, codes = {}, {}, {}
    for a in ("mlp", "cnn"):
        state = torch.load(group / f"ae_{a}" / "best.pt", map_location=device, weights_only=True)
        enc[a], dec[a] = encoder("tiny", a, width).to(device).eval(), decoder("tiny", width).to(device).eval()
        enc[a].load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
        dec[a].load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})
        codes[a] = {s: encode(enc[a], data, s).double() for s in ("train", "val", "test")}
    z = codes["cnn"]
    theta, shift = fit_reader(z["train"], data.target["train"], z["val"], data.target["val"])
    labels = torch.as_tensor(data.labels["test"], device=device)
    index = int(((z["test"] @ theta + shift).argmax(1) == labels).nonzero()[0])
    m, t = affine_map(codes["mlp"], z)
    native, moved = z["test"][index], codes["mlp"]["test"][index] @ m + t
    scale = z["train"].std(0, unbiased=False)
    u, sv, _ = torch.linalg.svd(scale[:, None] * theta, full_matrices=False)
    rank = int((sv > sv[0] * 1e-10).sum())
    seen = (moved - native) / scale @ (u[:, :rank] @ u[:, :rank].T)
    hidden = (moved - native) / scale - seen
    four = torch.stack([native, moved, native + hidden * scale, native + seen * scale])
    truth = data.batch("test", torch.tensor([index], device=device))
    pixels = dec["cnn"](four.float()).clamp(0, 1)
    errors = (pixels - truth).square().mean((1, 2, 3))
    read = (four @ theta + shift).argmax(1).tolist()
    wnid = sorted((TINY / "wnids.txt").read_text().split())
    names = dict(line.split("\t", 1) for line in (TINY / "words.txt").read_text().splitlines())
    label = int(labels[index])
    info = dict(index=index, width=width, seed=seed, rank=rank, label=names[wnid[label]],
                read=[names[wnid[i]] for i in read], mse=errors.tolist())
    images = torch.cat([truth, pixels]).permute(0, 2, 3, 1).cpu().numpy()
    return images, info


def decoded_example():
    with np.load(EXPERIMENTS / "reader_subspace" / "digit.npz") as sample:
        assert int(sample["sample_id"]) == 60001
        digits, digit_errors = sample["images"], sample["mse"]
    images, info = tiny_example()
    print(json.dumps(info, indent=1))
    (OUT / "tiny_example.json").write_text(json.dumps(info, indent=1) + "\n")
    fig, axes = plt.subplots(2, 5, figsize=(9.35, 4.15))
    fig.subplots_adjust(wspace=0.12, hspace=0.3)
    titles = ["Input", "Native", "Affine", "Fix scores", "Fix null"]
    rows = [("MNIST", digits, digit_errors, "ID 60001"),
            ("Tiny ImageNet", images, info["mse"], info["label"].split(",")[0].capitalize())]
    for row, (name, shown, errors, first) in enumerate(rows):
        for k, ax in enumerate(axes[row]):
            ax.imshow(shown[k], cmap="gray_r" if row == 0 else None, vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[k], fontsize=15, pad=6)
            ax.set_xlabel(first if k == 0 else f"MSE {errors[k - 1]:.4f}", fontsize=13)
        axes[row, 0].set_ylabel(name, fontsize=13, fontweight="bold")
    save(fig, "reader_digit")


def tiny_readers():
    """Native, relabeled and constant reader outputs on Tiny ImageNet, scored as in
    the MNIST audit (2500 same-class and 2500 different-class test pairs)."""
    device = torch.device("cuda")
    data = Data("tiny", device)
    y, labels = data.target["test"], data.labels["test"]
    rng = np.random.default_rng(20261004)
    left, right = [], []
    for same in (True, False):
        for _ in range(2500):
            i = int(rng.integers(len(y)))
            pool = np.flatnonzero((labels == labels[i]) if same else (labels != labels[i]))
            left.append(i)
            right.append(int(rng.choice(pool[pool != i])))
    dist = lambda v: np.linalg.norm(v[left] - v[right], axis=1)
    reference = dist(y)

    def measure(out):
        return dict(accuracy=float((out.argmax(1) == labels).mean()),
                    distance=float(np.abs(dist(out) - reference).mean() / reference.mean()))

    saved = json.loads((OUT / "tiny_ae_results.json").read_text())["native"]
    stored = {(r["d"], r["seed"], r["model"]): r["mse"] for r in saved}
    result = {}
    with torch.no_grad():
        for d in (32, 128):
            rows = {"native": [], "cyclic": [], "constant": []}
            for seed in (11, 23, 37):
                group = RUNS / "main" / "tiny" / f"d{d}" / f"seed{seed}"
                for a in ("mlp", "cnn", "transformer"):
                    state = torch.load(group / f"ae_{a}" / "best.pt", map_location=device, weights_only=True)
                    enc = encoder("tiny", a, d).to(device).eval()
                    enc.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
                    z = {p: encode(enc, data, p).double() for p in ("train", "val", "test")}
                    theta, shift = fit_reader(z["train"], data.target["train"], z["val"], data.target["val"])
                    out = (z["test"] @ theta + shift).cpu().numpy()
                    assert abs(((out - y) ** 2).mean() - stored[d, seed, a]) < 1e-5
                    rows["native"].append(measure(out))
                    rows["cyclic"].append(measure(np.roll(out, 1, axis=1)))
            rows["constant"].append(measure(np.tile(data.target["train"].mean(0), (len(y), 1))))
            result[d] = {k: {m: float(np.mean([r[m] for r in v])) for m in ("accuracy", "distance")}
                         for k, v in rows.items()}
    return result


def semantic():
    audit = json.loads((RESULTS / "semantic_audit" / "summary.json")
                       .read_text(encoding="utf-8"))["groups"]
    tiny = json.loads((OUT / "tiny_ae_results.json").read_text())
    readers = tiny_readers()
    (OUT / "tiny_semantic.json").write_text(json.dumps(readers, indent=1) + "\n")
    mean = lambda v: float(np.mean(list(v)))
    models = ("mlp", "cnn", "transformer")
    pick = lambda name, d: [g for g in audit if g["dataset"] == name and g["dimension"] == d]

    def control(d, kind, metric):
        groups = pick("mnist", d)
        if kind == "native":
            return mean(g["native"][m][metric] for g in groups for m in models)
        if kind == "cyclic":
            return mean(g["controls"][m + "_cyclic_semantic_permutation"][metric] for g in groups for m in models)
        return mean(g["controls"]["training_target_mean"][metric] for g in groups)

    fig = plt.figure(figsize=(10.4, 6.1), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    upper, lower = top.subplots(1, 2), bottom.subplots(1, 3)
    kinds = [("native", "Native reader", "#287b68"), ("cyclic", "Cyclic relabeling", "#b24a8e"),
             ("constant", "Constant target mean", "#777777")]
    for panel, (ax, metric) in enumerate(zip(upper, ("accuracy", "pair_distance_relative_mae"))):
        for j, (kind, label, color) in enumerate(kinds):
            values = [control(d, kind, metric) for d in (8, 32)]
            values += [readers[d][kind]["accuracy" if panel == 0 else "distance"] for d in (32, 128)]
            if panel == 0:
                values = [100 * v for v in values]
            x = np.array([0, 1, 2.25, 3.25]) + (j - 1) * 0.29
            bars = ax.bar(x, values, width=0.28, color=color, label=label)
            if panel == 0:
                ax.bar_label(bars, fmt="%.1f", fontsize=8.5, padding=1)
        ax.set_xticks([0, 1, 2.25, 3.25], ["d = 8", "d = 32", "d = 32", "d = 128"])
        for x, name in ((0.5, "MNIST"), (2.75, "Tiny ImageNet")):
            ax.text(x, -0.17, name, transform=ax.get_xaxis_transform(), ha="center", fontsize=11)
        ax.set_xlim(-0.6, 3.85)
    upper[0].set_title("A   Named class accuracy changes", loc="left")
    upper[0].set_ylabel("Argmax accuracy (%)")
    upper[0].set_ylim(0, 118)
    upper[0].legend(loc="upper right", frameon=False, fontsize=9.5)
    upper[1].set_title("B   Score distances are unchanged", loc="left")
    upper[1].set_ylabel("Relative pair-distance MAE")
    upper[1].set_ylim(0, 1.18)
    upper[1].text(1.6, 1.09, "Native = cyclic exactly, up to roundoff", ha="center", fontsize=9.5)
    methods = ("identity", "procrustes", "affine", "shuffled_affine", "constant_code")
    keys = ("raw", "orthogonal", "affine", "shuffled", "constant")
    ticks = ["Native", "Identity", "Procr.", "Affine", "Shuffled", "Constant"]
    for ax, name, title in zip(lower, ("mnist", "etth1", "tiny"), ("C   MNIST", "D   ETTh1", "E   Tiny ImageNet")):
        widths = (32, 128) if name == "tiny" else (8, 32)
        for d in widths:
            if name == "tiny":
                t = [r for r in tiny["transfers"] if r["d"] == d]
                values = [mean(r["mse"] for r in tiny["native"] if r["d"] == d)]
                values += [mean(r[k]["mse"] for r in t) for k in keys]
            else:
                groups = pick(name, d)
                values = [mean(g["native"][m]["semantic_mse"] for g in groups for m in models)]
                values += [mean(v[m]["semantic_mse"] for g in groups for v in g["transfer"].values()) for m in methods]
            color, mark = STYLE[d]
            ax.plot(range(6), values, marker=mark, color=color, linewidth=1.6, label=f"d = {d}")
            print(name, d, [float(f"{v:.3g}") for v in values])
        ax.set_xticks(range(6), ticks, rotation=45, ha="right", rotation_mode="anchor", fontsize=9.5)
        if name == "tiny":  # all values are close to the constant predictor
            line = lower[2].lines
            for curve in line:
                curve.set_ydata(1000 * np.asarray(curve.get_ydata()))
            ax.set_ylim(4.9, 5.1)
            ax.set_yticks([4.9, 4.95, 5.0, 5.05, 5.1])
            ax.set_ylabel("MSE ($\\times 10^{-3}$, zoomed)")
        else:
            ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", which="major", alpha=0.2)
        ax.legend(frameon=False, fontsize=9.5)
    lower[0].set_ylabel("Semantic target MSE")
    save(fig, "semantic_fidelity_and_transport")
    print(json.dumps(readers, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reader_gain()
    decoded_example()
    semantic()
