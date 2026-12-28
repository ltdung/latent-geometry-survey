"""Report the completed frozen-code semantic audit without fitting any model.

Writes only REPORT.md and one PDF/PNG figure in the specified results directory.
All aggregates are descriptive, with declared model/direction/seed weighting.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("mlp", "cnn", "transformer")
DATASETS = ("mnist", "etth1")
DIMS = (8, 32)
SEEDS = (11, 23, 37, 51, 71)
METHODS = ("identity", "procrustes", "affine", "shuffled_affine", "constant_code")
NAMES = {"identity": "Identity", "procrustes": "Procrustes", "affine": "Paired affine",
         "shuffled_affine": "Shuffled affine", "constant_code": "Constant code"}
PAIRS = tuple(f"{a}__to__{b}" for a, b in itertools.permutations(MODELS, 2))


def mean(values):
    return statistics.mean(list(values))


def fmt(value):
    return f"{value:.5g}"


def signed(value):
    return f"{value:+.5g}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(summary):
    assert summary["status"] == "complete", "Do not report an incomplete audit"
    assert summary["counts"] == {"groups": 20, "semantic_readouts": 60,
                                 "directed_alignment_pairs": 120,
                                 "transferred_readout_evaluations": 600}
    groups = summary["groups"]
    observed = {(g["dataset"], g["dimension"], g["seed"]) for g in groups}
    assert len(groups) == len(observed) == 20
    assert observed == set(itertools.product(DATASETS, DIMS, SEEDS))
    for group in groups:
        assert set(group["native"]) == set(MODELS)
        assert set(group["transfer"]) == set(PAIRS)
        for pair in PAIRS:
            assert set(group["transfer"][pair]) == set(METHODS)
            dest = pair.split("__to__")[1]
            native = group["native"][dest]["semantic_mse"]
            for result in group["transfer"][pair].values():
                assert math.isfinite(result["semantic_mse"])
                assert math.isclose(result["semantic_mse"] - native,
                                    result["semantic_mse_excess_over_destination"], abs_tol=1e-12)
        if group["dataset"] == "mnist":
            for model in MODELS:
                permuted = group["controls"][model + "_cyclic_semantic_permutation"]
                native = group["native"][model]
                assert permuted["distance_max_change_from_native"] < 1e-12
                assert math.isclose(native["pair_distance_mae"], permuted["pair_distance_mae"], abs_tol=1e-12)


def groups(summary, dataset, dimension):
    return [g for g in summary["groups"] if g["dataset"] == dataset and g["dimension"] == dimension]


def native_records(selected):
    return [g["native"][model] for g in selected for model in MODELS]


def transfer_records(selected, method):
    return [g["transfer"][pair][method] for g in selected for pair in PAIRS]


def controls(selected, name):
    if name == "native":
        return native_records(selected)
    if name == "cyclic":
        return [g["controls"][m + "_cyclic_semantic_permutation"] for g in selected for m in MODELS]
    return [g["controls"]["training_target_mean"] for g in selected]


def figure(summary, out):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained")
    colors = ("#287b68", "#b24a8e", "#777777")
    labels = ("Native reader", "Cyclic relabeling", "Constant target mean")
    for panel, metric in enumerate(("accuracy", "pair_distance_relative_mae")):
        ax = axes[0, panel]
        for j, (key, label, color) in enumerate(zip(("native", "cyclic", "constant"), labels, colors)):
            values = [mean(v[metric] for v in controls(groups(summary, "mnist", d), key)) for d in DIMS]
            if metric == "accuracy":
                values = [100 * v for v in values]
            ax.bar(np.arange(2) + (j - 1) * .25, values, width=.24, color=color, label=label)
        ax.set_xticks(range(2), ["d = 8", "d = 32"])
        ax.set_ylim(bottom=0)
        ax.set_title("A  Named digit accuracy changes" if panel == 0 else "B  Score distances are unchanged", loc="left")
        ax.set_ylabel("MNIST argmax accuracy (%)" if panel == 0 else "Pair-distance MAE / reference mean distance")
        if panel == 0:
            ax.set_ylim(0, 100)
            ax.legend(loc="upper left", fontsize=8)
        else:
            ax.set_ylim(0, 1.14)
            ax.text(.5, 1.065, "Native = cyclic exactly, up to roundoff", ha="center", fontsize=9)
    for column, dataset in enumerate(DATASETS):
        ax = axes[1, column]
        for d, color, marker in ((8, "#3465a4", "o"), (32, "#9a5a26", "s")):
            selected = groups(summary, dataset, d)
            values = [mean(v["semantic_mse"] for v in native_records(selected))]
            values += [mean(v["semantic_mse"] for v in transfer_records(selected, method)) for method in METHODS]
            ax.plot(range(6), values, marker=marker, color=color, linewidth=1.6, label=f"d = {d}")
        ax.set_xticks(range(6), ["Native", "Identity", "Procrustes", "Paired\naffine", "Shuffled\naffine", "Constant\ncode"], fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("Semantic target MSE (log scale)")
        ax.set_title(("C  MNIST" if column == 0 else "D  ETTh1") + ": destination reader stays fixed", loc="left")
        ax.grid(axis="y", which="major", alpha=.2)
        ax.legend(fontsize=9)
    fig.suptitle("Named semantic correspondence is not determined by distances\nExploratory frozen-code audit", fontsize=13)
    fig.supxlabel("Descriptive means, no confidence intervals. Native/permuted: 15 readers per dimension; each transport method: 30 directed-pair/seed results.", fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"semantic_fidelity_and_transport.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(summary, out):
    maximum_change = max(v["distance_max_change_from_native"] for g in summary["groups"]
                         if g["dataset"] == "mnist" for k, v in g["controls"].items() if "cyclic" in k)
    lines = ["# Exploratory audit of semantic fidelity and cross-model correspondence", "",
        "The archived codes retain information about the named targets, but useful native readouts do not make raw codes interchangeable. "
        "Paired affine transport substantially reduces the error of a fixed destination reader relative to raw code exchange on average. "
        "It still adds positive semantic MSE on average in every dataset/dimension group. Separately, a cyclic relabeling preserves every "
        "MNIST score distance while sharply changing accuracy against named digit labels. Distance agreement alone therefore cannot identify those names.", "",
        "This is an exploratory reanalysis of an already inspected test split. No encoder, decoder, or alignment map was retrained. "
        "The completed audit fitted **60 frozen-code ridge readers** and evaluated **120 directed model/seed/dimension pairs using five archived maps each (600 transfers)**.", "",
        "## Targets, readers, and separate questions", "",
        "MNIST references are ten named one-hot digit coordinates with equal weights (W = I). A same-digit pair has reference distance 0 and a "
        "different-digit pair has distance sqrt(2). This is a task-specific pseudometric on images: it intentionally ignores variation within a digit class. "
        "Ridge outputs are real-valued scores, not probabilities; argmax is used only for accuracy.", "",
        "ETTh1 references are three summaries of the observed 96-hour OT history: its last value, mean, and ordinary-least-squares slope per hour. "
        "Each is centered and divided by its own training-window standard deviation. The standard deviations are "
        + ", ".join(fmt(v) for v in summary["targets"]["etth1"]["scale"]) + ", respectively. "
        "This fixes a diagonal target metric with inverse-variance weights; these are empirical scales, not physical tolerances. "
        "The three correlated anchors can weight related distinctions more than once. They do not identify hidden physical state or measure forecasting.", "",
        "Each linear ridge reader is fitted on training codes after training-only coordinate scaling, with an unpenalized intercept. "
        "Validation target MSE selects among lambda = {1e-6, 0.001, 0.1, 1}; there is no validation refit. Native evaluation applies a reader to its own model's code. "
        "Transport evaluation applies the destination's unchanged reader to T(source code). The five T maps were already fitted by the neural experiment "
        "using code correspondence, not these semantic targets. Shared-coordinate evaluation compares independently trained semantic-reader outputs directly, without T.", "",
        "Semantic MSE is the mean squared coordinate error, ||prediction - reference||² / number of targets, averaged over test examples. "
        "Pair-distance MAE compares Euclidean distances between reader outputs against reference distances on 5,000 fixed sampled pairs. "
        "MNIST uses 2,500 same-digit and 2,500 different-digit pairs with equal stratum weights, not natural class-pair frequencies. "
        "ETTh1 uses distinct-index pairs; their histories may overlap. All methods use identical references and pairs.", "",
        "## Metric-only ambiguity control", "",
        "Cyclically rotating all ten output columns changes their named meaning without changing Euclidean distances. "
        "The maximum checked distance change is " + fmt(maximum_change) + ". These are imperfect learned scores: "
        "some previous mistakes become correct after rotation, so zero accuracy is not a mathematical prediction of this control. "
        "Also, the original pair distances are imperfect; the control demonstrates indistinguishability by distance, not an empirically perfect semantic metric.", "",
        "| Code dimension | Output | Named-digit accuracy | Semantic MSE | Pair-distance MAE |",
        "|---:|---|---:|---:|---:|"]
    for d in DIMS:
        selected = groups(summary, "mnist", d)
        for key, label in (("native", "Native reader"), ("cyclic", "Cyclic relabeling"), ("constant", "Constant target mean")):
            records = controls(selected, key)
            lines.append(f"| {d} | {label} | {mean(v['accuracy'] for v in records):.2%} | "
                         f"{fmt(mean(v['semantic_mse'] for v in records))} | {fmt(mean(v['pair_distance_mae'] for v in records))} |")
    lines += ["", "Native and cyclic rows average 15 readers (three models × five seeds). The constant predictor repeats the same "
        "training class-frequency vector; repetitions are not independent evidence. Its score distances are zero, but its distance **error** is nonzero.", "",
        "![Semantic fidelity and transport](semantic_fidelity_and_transport.png)", "",
        "Figure: panels A–B use the control averages above. Panels C–D compare native mean MSE with transferred fixed-reader mean MSE on a logarithmic scale. "
        "Native means average 15 readers; each method averages 30 directed-pair/seed results (six directions × five seeds), giving every direction and seed equal weight. "
        "Destination-native errors would have the same mean under that weighting because each destination appears twice. These are descriptive means with no error bars or confidence intervals.", "",
        "## Native recoverability and shared semantic coordinates", "",
        "| Dataset | d | Native target MSE | Constant-target MSE | Native pair-distance MAE | Same-input shared-coordinate disagreement MSE | Cross-model pair-distance MAE |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, d in itertools.product(DATASETS, DIMS):
        selected = groups(summary, dataset, d)
        native = native_records(selected)
        shared = [v for g in selected for v in g["shared_coordinates"].values()]
        constant = [g["controls"]["training_target_mean"] for g in selected]
        lines.append(f"| {dataset} | {d} | {fmt(mean(v['semantic_mse'] for v in native))} | "
                     f"{fmt(mean(v['semantic_mse'] for v in constant))} | {fmt(mean(v['pair_distance_mae'] for v in native))} | "
                     f"{fmt(mean(v['same_input_disagreement_mse'] for v in shared))} | {fmt(mean(v['cross_model_pair_distance_mae'] for v in shared))} |")
    lines += ["", "Shared-coordinate quantities average three unordered model pairs × five seeds. The stored cross-model pair-distance statistic "
        "uses the audit's fixed endpoint ordering; it is not a separate average over both endpoint orientations. "
        "Agreement between readers is distinct from agreement with the external target: two biased readers could agree. "
        "Neither small disagreement nor good linear recovery implies a unique latent coordinate system or recovery of all semantics.", "",
        "## Transport through a fixed semantic reader", "",
        "Each row averages all 30 directed-pair/seed results, without trimming outliers. Δ is transfer semantic MSE minus the **same destination reader's** native MSE "
        "within the same seed; positive values indicate worse target prediction. The min/max and count expose adverse or favorable cases hidden by an average. "
        "Prediction disagreement is MSE between transported and native destination outputs, a separate quantity from target error.", "",
        "| Dataset | d | Existing map | Target MSE | Mean Δ | Individual Δ range | Δ > 0 | Destination prediction disagreement MSE |",
        "|---|---:|---|---:|---:|---|---:|---:|"]
    for dataset, d in itertools.product(DATASETS, DIMS):
        selected = groups(summary, dataset, d)
        for method in METHODS:
            records = transfer_records(selected, method)
            delta = [v["semantic_mse_excess_over_destination"] for v in records]
            lines.append(f"| {dataset} | {d} | {NAMES[method]} | {fmt(mean(v['semantic_mse'] for v in records))} | "
                         f"{signed(mean(delta))} | [{signed(min(delta))}, {signed(max(delta))}] | "
                         f"{sum(v > 0 for v in delta)}/30 | {fmt(mean(v['destination_prediction_disagreement_mse'] for v in records))} |")
    lines += ["", "Large identity-transfer errors are retained. Real-valued linear readers can extrapolate to extreme scores when presented "
        "with a different model's unaligned coordinates; there is no probability-bound guarantee. Shuffled and constant controls test whether paired "
        "correspondence contributes information. With an affine linear reader and an unpenalized intercept, reading the destination's training-mean code "
        "produces the training target mean, explaining their equal errors here.", "",
        "## All affine directions and paired comparisons", "",
        "Direction labels identify endpoints, not an architecture ranking. Each mean uses five seeds. Δ affine−identity and Δ affine−Procrustes compare "
        "methods within the same directed pair and seed; negative means favor affine. The final two counts show seeds where affine is worse than the corresponding method.", "",
        "| Dataset | d | Direction | Affine target MSE | Mean excess over destination | Excess > 0 | Mean Δ affine−identity | Mean Δ affine−Procrustes | Affine worse: identity / Procrustes |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for dataset, d in itertools.product(DATASETS, DIMS):
        selected = groups(summary, dataset, d)
        for pair in PAIRS:
            entries = [g["transfer"][pair] for g in selected]
            affine = [v["affine"] for v in entries]
            delta_id = [v["affine"]["semantic_mse"] - v["identity"]["semantic_mse"] for v in entries]
            delta_proc = [v["affine"]["semantic_mse"] - v["procrustes"]["semantic_mse"] for v in entries]
            lines.append(f"| {dataset} | {d} | {pair.replace('__to__', ' → ')} | "
                         f"{fmt(mean(v['semantic_mse'] for v in affine))} | "
                         f"{signed(mean(v['semantic_mse_excess_over_destination'] for v in affine))} | "
                         f"{sum(v['semantic_mse_excess_over_destination'] > 0 for v in affine)}/5 | "
                         f"{signed(mean(delta_id))} | {signed(mean(delta_proc))} | "
                         f"{sum(v > 0 for v in delta_id)}/5 / {sum(v > 0 for v in delta_proc)}/5 |")
    lines += ["", "A negative excess can occur because the destination's native representation and reader are imperfect; zero excess is not a mathematical lower bound. "
        "Conversely, positive excess is evidence of degradation for this fixed readout, not proof that semantic information has been irreversibly destroyed. "
        "Other readouts or transport classes might recover it. Affine is not uniformly better than Procrustes across every direction and seed.", "",
        "## Limits and retained evidence", "",
        "This audit measures target recoverability, named correspondence, and task-specific distances. It does not establish a universal semantic metric. "
        "The targets cover digit identity and three observed OT summaries only. Linear-reader failure does not prove information is absent, and linear-reader success "
        "does not establish causal, physical, or complete semantic identification. No controlled perturbation, unseen condition, OOD, hidden-state, or forecast test "
        "was performed. No VAE or JEPA result is included. The test split had already been examined, so all findings are exploratory.", "",
        "Seed repetitions use the same examples; time windows overlap and sampled pairs reuse observations. No confidence interval or independent-replication claim is made. "
        "Pairwise distance metrics and coordinate MSE use different normalizations and must not be compared as if they share a scale. "
        "Five-seed averages cannot resolve all model/target-specific failures: the unabridged JSON retains per-model/per-target errors, worst-digit accuracy, "
        "chronological fifths, all map results, selected penalties, and negative controls. Per-example errors and native/affine predictions remain in each group directory.", "",
        "- [Full audit summary](summary.json); per-group files: `<dataset>/d<dimension>/seed<seed>/metrics.json`, `per_sample_mse.npz`, and `readouts_and_predictions.npz`.",
        "- [Standalone figure PDF](semantic_fidelity_and_transport.pdf) and [PNG](semantic_fidelity_and_transport.png).",
        "- Reference arrays: `mnist_references.npz` and `etth1_references.npz`; preserved audit implementation: `audit_source.py`.",
        "- Summary SHA-256: `" + digest(out / "summary.json") + "`.",
        "- Report script SHA-256: `" + digest(Path(__file__)) + "`.",
        "- Plotting versions: NumPy " + np.__version__ + ", Matplotlib " + matplotlib.__version__ + ".", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results_20261004")
    args = parser.parse_args()
    out = args.results.resolve()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    validate(summary)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure(summary, out)
    write_report(summary, out)
    print(json.dumps({"status": "complete", "report": str(out / "REPORT.md"),
                      "figure": str(out / "semantic_fidelity_and_transport.pdf"),
                      "counts": summary["counts"]}, indent=2))


if __name__ == "__main__":
    main()
