"""Aggregate evaluation.json files into LaTeX tables, a figure and results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42  # IEEE rejects Type 3 fonts
import numpy as np

from common import ARCHS, RUNS

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "results" / "joint_embedding"
for _sub in ("tables", "figures"):
    (PAPER / _sub).mkdir(parents=True, exist_ok=True)
DATASETS = [("mnist", "MNIST", (8, 32), 5), ("etth1", "ETTh1", (8, 32), 5), ("tiny", "Tiny ImageNet", (32, 128), 3)]
MAPS = ("raw", "orthogonal", "whitened_orthogonal", "affine", "shuffled", "constant")
CLASSES = [("ae", "ae"), ("jepa", "jepa"), ("ae", "jepa"), ("jepa", "ae")]
LABEL = {"ae": "AE", "jepa": "JEPA"}


def load(run="main"):
    out = {}
    for name, _, dims, seeds in DATASETS:
        for d in dims:
            files = sorted((RUNS / run / name / f"d{d}").glob("seed*/evaluation.json"))
            if len(files) != seeds:
                raise SystemExit(f"{name} d={d}: {len(files)} of {seeds} seeds evaluated")
            out[name, d] = [json.loads(f.read_text()) for f in files]
    return out


def mean(values):
    return float(np.mean(values))


def main():
    groups = load()
    summary = {"native": [], "transfer": []}
    for name, label, dims, _ in DATASETS:
        key = "mse" if name == "etth1" else "accuracy"
        for d in dims:
            runs = groups[name, d]
            for objective in ("ae", "jepa"):
                for arch in ARCHS:
                    rows = [r["native"][f"{objective}_{arch}"] for r in runs]
                    summary["native"].append({"dataset": name, "d": d, "objective": objective, "arch": arch,
                        **{k: mean([x[k] for x in rows]) for k in rows[0]},
                        "sd": float(np.std([x[key] for x in rows], ddof=1))})
            for a, b in CLASSES:
                pairs = [(r, f"{a}_{s}>{b}_{t}") for r in runs for s in ARCHS for t in ARCHS
                         if not (a == b and s == t)]
                row = {"dataset": name, "d": d, "source": a, "target": b, "n": len(pairs),
                       "cka": mean([r["transfer"][p]["cka"] for r, p in pairs])}
                for m in MAPS:
                    row[m] = mean([r["transfer"][p][m][key] for r, p in pairs])
                    row[m + "_probe_ratio"] = mean(
                        [r["transfer"][p][m]["probe_mse"] / r["native"][p.split(">")[1]]["probe_mse"]
                         for r, p in pairs])
                row["native_destination"] = mean([r["native"][p.split(">")[1]][key] for r, p in pairs])
                row["affine_beats_orthogonal"] = sum(
                    (r["transfer"][p]["affine"][key] - r["transfer"][p]["orthogonal"][key])
                    * (1 if key == "mse" else -1) < 0 for r, p in pairs)
                summary["transfer"].append(row)
    sensitivity_table(summary)
    pilot_table()
    (PAPER / "results.json").write_text(json.dumps(summary, indent=1))
    native_table(summary)
    transfer_table(summary)
    summary_table(summary)
    figure(summary)
    print("report written")


def native_table(summary):
    lines = [r"\begin{tabular}{@{}llrlrrr@{}}", r"\toprule",
             r"Data & Obj. & $d$ & Encoder & Reader & Probe MSE & $r_{\rm eff}$\\", r"\midrule"]
    names = {"mlp": "MLP", "cnn": "CNN", "transformer": "Transf."}
    last = None
    for r in summary["native"]:
        label = dict((n, l) for n, l, _, _ in DATASETS)[r["dataset"]]
        if last and last != r["dataset"]:
            lines.append(r"\midrule")
        last = r["dataset"]
        if r["dataset"] == "etth1":
            value = f"{r['mse']:.3f} $\\pm$ {r['sd']:.3f}"
        else:
            value = f"{100 * r['accuracy']:.2f} $\\pm$ {100 * r['sd']:.2f}"
        lines.append(f"{label} & {LABEL[r['objective']]} & {r['d']} & {names[r['arch']]} & {value} & "
                     f"{r['probe_mse']:.4f} & {r['effective_rank']:.1f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "jepa_native.tex").write_text("\n".join(lines) + "\n")


def transfer_table(summary):
    lines = [r"\begin{tabular}{@{}lrlrrrrrrrr@{}}", r"\toprule",
             r"Data & $d$ & Source$\to$dest. & CKA & Native & Raw & Orth. & Wh.+orth. & Affine & Shuf. & Const.\\",
             r"\midrule"]
    last = None
    for r in summary["transfer"]:
        label = dict((n, l) for n, l, _, _ in DATASETS)[r["dataset"]]
        if last and last != (r["dataset"], r["d"]):
            lines.append(r"\addlinespace[2pt]" if last[0] == r["dataset"] else r"\midrule")
        last = (r["dataset"], r["d"])
        fmt = (lambda v: f"{v:.3f}" if v < 100 else f"{v:.0f}") if r["dataset"] == "etth1" \
            else (lambda v: f"{100 * v:.1f}")
        cells = " & ".join(fmt(r[m]) for m in ("native_destination",) + MAPS)
        lines.append(f"{label} & {r['d']} & {LABEL[r['source']]}$\\to${LABEL[r['target']]} & "
                     f"{r['cka']:.2f} & {cells}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "jepa_transfer.tex").write_text("\n".join(lines) + "\n")


def summary_table(summary):
    """Compact main-text table: means over architectures and seeds, affine map."""
    lines = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Native reader} & \multicolumn{2}{c}{CKA} & \multicolumn{4}{c}{Recovered fraction, affine}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-10}",
             r"Data (measure) & $d$ & AE & JEPA & AE & JEPA & AE$\to$AE & JEPA$\to$JEPA & AE$\to$JEPA & JEPA$\to$AE\\",
             r"\midrule"]
    measure = {"mnist": "MNIST (acc. \\%)", "etth1": "ETTh1 (MSE)", "tiny": "Tiny ImageNet (acc. \\%)"}
    for name, _, dims, _ in DATASETS:
        for d in dims:
            rows = {(r["source"], r["target"]): r for r in summary["transfer"] if r["dataset"] == name and r["d"] == d}
            fmt = (lambda v: f"{v:.3f}") if name == "etth1" else (lambda v: f"{100 * v:.1f}")
            same = [rows["ae", "ae"], rows["jepa", "jepa"]]
            cells = [fmt(r["native_destination"]) for r in same] + [f"{r['cka']:.2f}" for r in same]
            for key in CLASSES:
                r = rows[key]
                cells.append(f"{(r['affine'] - r['constant']) / (r['native_destination'] - r['constant']):.2f}")
            lines.append(f"{measure[name]} & {d} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "jepa_summary.tex").write_text("\n".join(lines) + "\n")


def sensitivity_table(summary):
    """ETTh1 at every weight of the grid. The selected one is run "main"."""
    select = json.loads((RUNS / "select.json").read_text())["etth1"]
    chosen = json.loads((RUNS / "lambda.json").read_text())["etth1"]
    lines = [r"\begin{tabular}{@{}rlrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{JEPA native} & \multicolumn{4}{c}{CKA / recovered fraction, affine}\\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-8}",
             r"$d$ & $\lambda_{\rm reg}$ & MSE & $r_{\rm eff}$ & CKA J--J & J$\to$J & AE$\to$J & J$\to$AE\\"]
    out = []
    for d in (8, 32):
        lines.append(r"\midrule")
        for entry in select["table"]:
            lam = entry["lambda"]
            run = "main" if lam == chosen else f"sweep_{lam:g}"
            runs = [json.loads(f.read_text()) for f in
                    sorted((RUNS / run / "etth1" / f"d{d}").glob("seed*/evaluation.json"))]
            if len(runs) != 5:
                raise SystemExit(f"sweep {run} d={d}: {len(runs)} of 5 seeds")
            native = [r["native"][f"jepa_{a}"] for r in runs for a in ARCHS]
            row = {"d": d, "lambda": lam, "admissible": entry["admissible"],
                   "mse": mean([x["mse"] for x in native]),
                   "rank": mean([x["effective_rank"] for x in native])}
            for a, b in CLASSES:
                pairs = [(r, f"{a}_{s}>{b}_{t}") for r in runs for s in ARCHS for t in ARCHS
                         if not (a == b and s == t)]
                get = lambda m: mean([r["transfer"][p][m]["mse"] for r, p in pairs])
                base = mean([r["native"][p.split(">")[1]]["mse"] for r, p in pairs])
                row[f"{a}>{b}"] = (get("affine") - get("constant")) / (base - get("constant"))
                row[f"cka_{a}>{b}"] = mean([r["transfer"][p]["cka"] for r, p in pairs])
            out.append(row)
            mark = r"$^{\star}$" if lam == chosen else ("" if entry["admissible"] else r"$^{\times}$")
            fmt = lambda v: f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"
            lines.append(f"{d} & {lam:g}{mark} & {row['mse']:.3f} & {row['rank']:.1f} & "
                         f"{row['cka_jepa>jepa']:.2f} & {fmt(row['jepa>jepa'])} & {fmt(row['ae>jepa'])} & "
                         f"{fmt(row['jepa>ae'])}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "jepa_sensitivity.tex").write_text("\n".join(lines) + "\n")
    summary["sensitivity_etth1"] = out


def pilot_table():
    """Selection record: five seeds for MNIST and ETTh1, the single-model pilot for Tiny ImageNet."""
    select = json.loads((RUNS / "select.json").read_text())
    tiny = {r["lambda"]: r for r in json.loads((RUNS / "pilot.json").read_text())["tiny"]}
    chosen = json.loads((RUNS / "lambda.json").read_text())
    tables = {n: {t["lambda"]: t for t in select[n]["table"]} for n in ("mnist", "etth1")}
    grid = sorted(set(tables["mnist"]) | set(tables["etth1"]) | set(tiny))
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{MNIST} & \multicolumn{2}{c}{ETTh1} & Tiny ImageNet\\",
             r"$\lambda_{\rm reg}$ & acc.\ (\%) & min.\ $r_{\rm eff}$ & MSE & min.\ $r_{\rm eff}$ & acc.\ (\%)\\",
             r"\midrule"]
    for g in grid:
        cells = [f"{g:g}"]
        for name in ("mnist", "etth1"):
            t = tables[name].get(g)
            if t is None:
                cells += ["--", "--"]
                continue
            scale, digits = (100, 1) if name == "mnist" else (1, 3)
            v = f"{scale * t['score']:.{digits}f}" if scale * t["score"] < 100 or name == "mnist" else r"$>$100"
            if t["score"] < 10:
                v += f" $\\pm$ {scale * t['sd']:.{digits}f}"
            if g == chosen[name]:
                v = r"\textbf{" + v + "}"
            rank = f"{min(t['rank'].values()):.1f}" + ("" if t["admissible"] else r"$^{\times}$")
            cells += [v, rank]
        if g in tiny:
            v = f"{100 * tiny[g]['accuracy']:.2f}"
            cells.append(r"\textbf{" + v + "}" if g == chosen["tiny"] else v)
        else:
            cells.append("--")
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "pilot.tex").write_text("\n".join(lines) + "\n")


def figure(summary):
    """Recovered fraction of the destination's native performance, above the constant control."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
    maps = [("raw", "Raw"), ("orthogonal", "Orthogonal"), ("whitened_orthogonal", "Whiten + orth."),
            ("affine", "Affine")]
    colors = ["#9e9e9e", "#1f5a99", "#6baed6", "#b23b3b"]
    for ax, (name, label, dims, _) in zip(axes, DATASETS):
        d = dims[-1]
        rows = [r for r in summary["transfer"] if r["dataset"] == name and r["d"] == d]
        for j, (m, title) in enumerate(maps):
            values = [(r[m] - r["constant"]) / (r["native_destination"] - r["constant"]) for r in rows]
            ax.bar(np.arange(4) + (j - 1.5) * 0.2, np.clip(values, -0.25, 2.0), 0.2,
                   color=colors[j], label=title)
        ax.set_xticks(range(4), [f"{LABEL[r['source']]}\u2192{LABEL[r['target']]}" for r in rows], fontsize=8)
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{label}, d = {d}", fontsize=10)
        ax.set_ylim(-0.25, 2.0)
    axes[0].set_ylabel("Recovered fraction of native reader")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(PAPER / "figures" / "jepa_transfer.pdf")
    fig.savefig(PAPER / "figures" / "jepa_transfer.png", dpi=150)


if __name__ == "__main__":
    main()
