#!/usr/bin/env python3
"""Aggregate completed AE groups without training, fitting maps, or test tuning.

Writes REPORT.md, summary.json, results_table.tex, and PNG/PDF figures under
RUN_DIR/report. Missing or unfinished groups produce an explicitly partial
report. Run only after the training process has finished writing its artifacts.
"""
from __future__ import annotations

import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


HERE = Path(__file__).resolve().parent
DATASETS = ("mnist", "etth1")
DIMENSIONS = (8, 32)
SEEDS = (11, 23, 37, 51, 71)
MODELS = ("mlp", "cnn", "transformer")
METHODS = ("identity", "procrustes", "affine", "shuffled_affine", "constant_code")
LABELS = {"mlp": "A: MLP", "cnn": "B: CNN", "transformer": "C: Transformer"}
COLORS = {"mlp": "#216f5a", "cnn": "#b46528", "transformer": "#7953ab"}
PAIRS = tuple((a, b) for a in MODELS for b in MODELS if a != b)


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def stats(values) -> dict[str, Any]:
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "values": values}


def metric_path(payload, *keys):
    for key in keys:
        if not isinstance(payload, dict) or key not in payload:
            return None
        payload = payload[key]
    return payload


def format_stat(value: dict[str, Any], digits: int = 4) -> str:
    if value["mean"] is None:
        return "not run"
    if value["sample_sd"] is None:
        return f"{value['mean']:.{digits}g} (n={value['n']}; SD unavailable)"
    return f"{value['mean']:.{digits}g} ± {value['sample_sd']:.{digits}g}"


def validate_evaluation(evaluation: dict, dataset: str) -> None:
    for section in ("reconstruction", "noncollapse"):
        if not all(model in evaluation.get(section, {}) for model in MODELS):
            raise ValueError(f"Incomplete {section}")
    for source, target in PAIRS:
        pair = f"{source}__to__{target}"
        entry = evaluation.get("pairwise", {}).get(pair, {})
        if not all(method in entry.get("methods", {}) for method in METHODS):
            raise ValueError(f"Incomplete alignment methods for {pair}")
    if dataset == "etth1":
        forecasts = evaluation.get("forecast", {})
        if not all(model in forecasts.get("native", {}) for model in MODELS):
            raise ValueError("Incomplete native forecasts")
        for source, target in PAIRS:
            if not all(method in forecasts.get("transfer", {}).get(f"{source}__to__{target}", {})
                       for method in METHODS):
                raise ValueError("Incomplete transferred forecasts")
        if not all(name in forecasts.get("baselines", {})
                   for name in ("persistence", "daily_seasonal", "training_mean")):
            raise ValueError("Incomplete forecast baselines")
    for model in MODELS:
        value = evaluation["reconstruction"][model]["mse"]["mean"]
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid native reconstruction MSE")


def collect(run_dir: Path) -> dict[str, Any]:
    config = read_json(run_dir / "config.json", {})
    provenance = read_json(run_dir / "provenance.json", {})
    progress = read_json(run_dir / "progress.json", {})
    groups, problems, training_records = [], [], []
    completed_ae = completed_heads = 0
    expected_epochs = int(config.get("ae_epochs", 30))
    for dataset, dim, seed in itertools.product(DATASETS, DIMENSIONS, SEEDS):
        directory = run_dir / dataset / f"d{dim}" / f"seed{seed}"
        for model in MODELS:
            training = read_json(directory / model / "training.json", {})
            model_config = read_json(directory / model / "model_config.json", {})
            forecast_training = read_json(directory / model / "forecast_head" / "training.json", {})
            finished = (training.get("status") == "completed"
                        and training.get("epochs_executed") == expected_epochs
                        and (directory / model / "best.pt").exists())
            completed_ae += int(finished)
            head_finished = (forecast_training.get("status") == "completed"
                             and (directory / model / "forecast_head" / "best.pt").exists())
            completed_heads += int(dataset == "etth1" and head_finished)
            if training:
                training_records.append({"dataset": dataset, "latent_dim": dim, "seed": seed,
                    "model": model, "completed": finished, "epochs_executed": training.get("epochs_executed"),
                    "best_epoch": training.get("best_epoch"), "elapsed_seconds": training.get("elapsed_seconds"),
                    "optimizer_steps": training.get("optimizer_steps"),
                    "peak_cuda_allocated_bytes_including_resident_data": training.get("peak_cuda_allocated_bytes_including_resident_data"),
                    "parameters": model_config.get("parameters", {}),
                    "forecast_head": {key: forecast_training.get(key) for key in
                        ("status", "epochs_executed", "best_epoch", "elapsed_seconds", "optimizer_steps")}
                        if dataset == "etth1" else None})
        path = directory / "evaluation.json"
        if not path.exists():
            problems.append(f"Missing evaluation: {dataset}/d{dim}/seed{seed}")
            continue
        try:
            evaluation = read_json(path)
            validate_evaluation(evaluation, dataset)
        except (ValueError, TypeError, KeyError) as error:
            problems.append(f"Invalid evaluation {dataset}/d{dim}/seed{seed}: {error}")
            continue
        groups.append({"dataset": dataset, "latent_dim": dim, "seed": seed,
                       "directory": directory, "evaluation": evaluation})
    complete = (len(groups) == 20 and completed_ae == 60 and completed_heads == 30
                and progress.get("status") == "completed")
    if progress.get("status") != "completed":
        problems.append(f"Run progress status is {progress.get('status', 'missing')!r}, not completed")
    return {"config": config, "provenance": provenance, "progress": progress,
            "groups": groups, "training_records": training_records,
            "status": "complete" if complete else "partial",
            "completed_evaluation_groups": len(groups), "completed_ae_models": completed_ae,
            "completed_forecast_heads": completed_heads, "problems": problems}


def aggregate(collected: dict) -> dict[str, Any]:
    groups = collected["groups"]
    rows, alignment, transfer = [], [], []
    for dataset, dim in itertools.product(DATASETS, DIMENSIONS):
        selected = [g for g in groups if g["dataset"] == dataset and g["latent_dim"] == dim]
        for model in MODELS:
            measured = [g["evaluation"] for g in selected]
            records = [r for r in collected["training_records"]
                       if r["dataset"] == dataset and r["latent_dim"] == dim and r["model"] == model and r["completed"]]
            parameter_variants = {json.dumps(r["parameters"], sort_keys=True) for r in records if r["parameters"]}
            row = {"dataset": dataset, "latent_dim": dim, "model": model,
                   "seeds": [g["seed"] for g in selected],
                   "native_mse": stats(e["reconstruction"][model]["mse"]["mean"] for e in measured),
                   "native_mae": stats(e["reconstruction"][model]["mae"]["mean"] for e in measured),
                   "per_sample_mse_p95": stats(e["reconstruction"][model]["mse"]["p95"] for e in measured),
                   "effective_rank": stats(e["noncollapse"][model]["effective_rank"] for e in measured),
                   "numerical_rank": stats(e["noncollapse"][model]["numerical_rank"] for e in measured),
                   "total_variance": stats(e["noncollapse"][model].get("total_variance", sum(e["noncollapse"][model]["variance"])) for e in measured),
                   "parameters": json.loads(next(iter(parameter_variants))) if len(parameter_variants) == 1 else None,
                   "parameter_counts_consistent": len(parameter_variants) <= 1,
                   "ae_seconds": stats(r["elapsed_seconds"] for r in records),
                   "best_ae_epoch": stats(r["best_epoch"] for r in records),
                   "ae_epochs_executed": sorted({r["epochs_executed"] for r in records}),
                   "forecast_mae_standardized": stats(metric_path(e, "forecast", "native", model, "standardized", "mae") for e in measured),
                   "forecast_mae_raw": stats(metric_path(e, "forecast", "native", model, "raw", "mae") for e in measured),
                   "forecast_rmse_raw": stats(metric_path(e, "forecast", "native", model, "raw", "rmse") for e in measured),
                   "forecast_seconds": stats(metric_path(r, "forecast_head", "elapsed_seconds") for r in records)}
            rows.append(row)
        for source, target in PAIRS:
            pair = f"{source}__to__{target}"
            cka = stats(g["evaluation"]["pairwise"][pair]["linear_cka"] for g in selected)
            for method in METHODS:
                method_results = [g["evaluation"]["pairwise"][pair]["methods"][method] for g in selected]
                ratios = []
                for g, result in zip(selected, method_results):
                    native = g["evaluation"]["reconstruction"][target]["mse"]["mean"]
                    ratios.append(result["cross_reconstruction_mse"]["mean"] / native if native > 0 else None)
                entry = {"dataset": dataset, "latent_dim": dim, "source": source, "target": target,
                         "method": method, "seeds": [g["seed"] for g in selected], "linear_cka": cka,
                         "coordinate_mse": stats(r["coordinate_mse"]["mean"] for r in method_results),
                         "cross_mse": stats(r["cross_reconstruction_mse"]["mean"] for r in method_results),
                         "cross_native_ratio": stats(ratios)}
                alignment.append(entry)
                if dataset == "etth1":
                    forecast_ratios = []
                    for g in selected:
                        f = g["evaluation"]["forecast"]
                        native = f["native"][target]["standardized"]["mae"]
                        forecast_ratios.append(f["transfer"][pair][method]["standardized"]["mae"] / native if native > 0 else None)
                    transfer.append({"latent_dim": dim, "source": source, "target": target, "method": method,
                        "mae_standardized": stats(g["evaluation"]["forecast"]["transfer"][pair][method]["standardized"]["mae"] for g in selected),
                        "mae_raw": stats(g["evaluation"]["forecast"]["transfer"][pair][method]["raw"]["mae"] for g in selected),
                        "transfer_native_ratio": stats(forecast_ratios)})
    baseline_groups = [g for g in groups if g["dataset"] == "etth1"]
    baselines = {}
    for name in ("persistence", "daily_seasonal", "training_mean"):
        entries = [g["evaluation"]["forecast"]["baselines"][name] for g in baseline_groups]
        # Baselines repeat across model groups on the same fixed test set. They
        # are not independent seed replicates: keep one value plus a consistency check.
        first = entries[0] if entries else None
        consistent = all(np.isclose(e["standardized"]["mae"], first["standardized"]["mae"], rtol=1e-10, atol=1e-12)
                         for e in entries) if first else True
        baselines[name] = {"metrics": first, "repeated_group_count": len(entries),
                           "same_test_value_across_groups": consistent}
    return {"native_rows": rows, "alignment_rows": alignment,
            "forecast_transfer_rows": transfer, "forecast_baselines": baselines}


def save_figure(fig, directory: Path, name: str, artifacts: list[str]) -> None:
    for extension in ("png", "pdf"):
        path = directory / f"{name}.{extension}"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        artifacts.append(path.name)
    plt.close(fig)


def native_figure(summary: dict, out: Path, artifacts: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")
    for panel, (dataset, metric, title, ylabel) in enumerate([
            ("mnist", "native_mse", "MNIST: image reconstruction", "Pixel MSE on [0, 1]"),
            ("etth1", "native_mse", "ETTh1: history reconstruction", "MSE across standardized channels"),
            ("etth1", "forecast_mae_raw", "ETTh1: next 96 hours of OT", "Forecast MAE (original OT units)")]):
        ax = axes[panel]
        for j, model in enumerate(MODELS):
            chosen = [next(r for r in summary["native_rows"] if r["dataset"] == dataset and r["latent_dim"] == d and r["model"] == model)
                      for d in DIMENSIONS]
            values = [r[metric]["mean"] if r[metric]["mean"] is not None else np.nan for r in chosen]
            errors = [r[metric]["sample_sd"] or 0 for r in chosen]
            ax.bar(np.arange(2) + (j - 1) * .24, values, .24, yerr=errors, capsize=3,
                   label=LABELS[model], color=COLORS[model])
        ax.set_xticks(range(2), [f"d = {d}" for d in DIMENSIONS])
        ax.set(title=title, ylabel=ylabel)
        ax.set_ylim(bottom=0)
        if panel == 2:
            for baseline, style in [("persistence", "--"), ("daily_seasonal", ":")]:
                entry = summary["forecast_baselines"][baseline]["metrics"]
                if entry:
                    ax.axhline(entry["raw"]["mae"], color="0.25", linestyle=style, linewidth=1.5,
                               label=baseline.replace("_", " "))
        ax.legend(fontsize=8)
    prefix = "PARTIAL — " if summary["status"] != "complete" else ""
    fig.suptitle(prefix + "Deterministic AEs: mean ± sample SD across training seeds", fontsize=13)
    save_figure(fig, out, "native_reconstruction_forecasting", artifacts)


def alignment_figure(summary: dict, out: Path, artifacts: list[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    values = [r["cross_native_ratio"]["mean"] for r in summary["alignment_rows"]
              if r["latent_dim"] == 32 and r["method"] in ("identity", "affine")
              and r["cross_native_ratio"]["mean"] is not None and r["cross_native_ratio"]["mean"] > 0]
    norm = LogNorm(vmin=min([1.0] + values), vmax=max([1.01] + values))
    image = None
    for row, dataset in enumerate(DATASETS):
        for col, method in enumerate(("identity", "affine")):
            ax = axes[row, col]
            matrix = np.full((3, 3), np.nan)
            for i, source in enumerate(MODELS):
                for j, target in enumerate(MODELS):
                    if i != j:
                        entry = next(r for r in summary["alignment_rows"] if r["dataset"] == dataset and r["latent_dim"] == 32
                                     and r["source"] == source and r["target"] == target and r["method"] == method)
                        value = entry["cross_native_ratio"]["mean"]
                        if value is not None and value > 0:
                            matrix[i, j] = value
            image = ax.imshow(np.ma.masked_invalid(matrix), norm=norm, cmap="viridis")
            for i in range(3):
                for j in range(3):
                    value = matrix[i, j]
                    text = "native" if i == j else (f"{value:.2f}×" if math.isfinite(value) else "not run")
                    color = "black" if i == j or not math.isfinite(value) else ("white" if norm(value) < .65 else "black")
                    ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10)
            ax.set_xticks(range(3), ["A: MLP", "B: CNN", "C: Trans."])
            ax.set_yticks(range(3), ["A: MLP", "B: CNN", "C: Trans."])
            ax.set(title=f"{dataset.upper()} · {method} · d = 32", xlabel="Destination decoder", ylabel="Source code")
    fig.colorbar(image, ax=axes, shrink=.75, label="Mean cross MSE / destination native MSE (log color scale)")
    prefix = "PARTIAL — " if summary["status"] != "complete" else ""
    fig.suptitle(prefix + "Six directed transfers per panel; mean of per-seed ratios", fontsize=13)
    save_figure(fig, out, "alignment_cross_native_ratios", artifacts)


def example_figures(collected: dict, summary: dict, out: Path, artifacts: list[str]) -> None:
    groups = collected["groups"]
    chosen = {name: next((g for g in groups if g["dataset"] == name and g["latent_dim"] == 32 and g["seed"] == 11), None)
              for name in DATASETS}
    if chosen["mnist"] and (chosen["mnist"]["directory"] / "examples.npz").exists():
        with np.load(chosen["mnist"]["directory"] / "examples.npz", allow_pickle=False) as examples:
            count = min(10, len(examples["input"]))
            fig, axes = plt.subplots(4, count, figsize=(13, 5.5), squeeze=False, layout="constrained")
            for row, key in enumerate(["input"] + [f"native_{name}" for name in MODELS]):
                for col in range(count):
                    ax = axes[row, col]
                    ax.imshow(examples[key][col].squeeze(), cmap="gray", vmin=0, vmax=1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if row == 0:
                        ax.set_title(f"ID {examples['ids'][col]}", fontsize=8)
                    if col == 0:
                        ax.set_ylabel("Input" if row == 0 else LABELS[MODELS[row - 1]], fontsize=9)
            fig.suptitle("MNIST: first ten saved test examples · d = 32 · seed 11 (not selected by error)")
            save_figure(fig, out, "mnist_native_examples", artifacts)
    if chosen["etth1"] and (chosen["etth1"]["directory"] / "examples.npz").exists():
        with np.load(chosen["etth1"]["directory"] / "examples.npz", allow_pickle=False) as examples:
            if "forecast_input" not in examples:
                return
            scale, mean = float(examples["ot_std"]), float(examples["ot_mean"])
            history = examples["forecast_input"][0, :, -1] * scale + mean
            target = examples["forecast_target"][0] * scale + mean
            fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
            axes[0].plot(np.arange(-len(history), 0), history, color="0.5", label="Observed OT history", linewidth=1.5)
            axes[0].plot(np.arange(len(target)), target, color="black", label="Actual future OT", linewidth=2)
            for model in MODELS:
                prediction = examples[f"forecast_{model}__{model}__native"][0] * scale + mean
                axes[0].plot(np.arange(len(target)), prediction, color=COLORS[model], label=LABELS[model])
            axes[0].axvline(-.5, color="0.5", linestyle=":")
            axes[0].set(title=f"First saved test forecast · origin ID {examples['forecast_ids'][0]} · d = 32 · seed 11",
                        xlabel="Hours relative to first forecast target", ylabel="Original OT data units")
            axes[0].legend(ncol=2, fontsize=9)
            selected = [g for g in groups if g["dataset"] == "etth1" and g["latent_dim"] == 32]
            for model in MODELS:
                curves = np.asarray([g["evaluation"]["forecast"]["native"][model]["per_lead_mae_raw"] for g in selected])
                center = curves.mean(axis=0)
                sd = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(center)
                leads = np.arange(1, len(center) + 1)
                axes[1].plot(leads, center, color=COLORS[model], label=LABELS[model])
                axes[1].fill_between(leads, np.maximum(0, center - sd), center + sd, color=COLORS[model], alpha=.15)
            baseline = summary["forecast_baselines"]["daily_seasonal"]["metrics"]
            if baseline:
                curve = baseline["per_lead_mae_raw"]
                axes[1].plot(range(1, len(curve) + 1), curve, color="0.35", linestyle=":", label="Daily seasonal")
            axes[1].set(title="All test origins · d = 32 · mean ± seed SD", xlabel="Forecast lead (hours)", ylabel="MAE in original OT data units")
            axes[1].legend(ncol=2, fontsize=9)
            save_figure(fig, out, "etth1_forecast_examples_and_leads", artifacts)


def latex_stat(value: dict) -> str:
    def number(x):
        text = f"{x:.3g}"
        if "e" in text:
            base, exponent = text.split("e")
            return base + r"\times10^{" + str(int(exponent)) + "}"
        return text
    if value["mean"] is None:
        return "---"
    if value["sample_sd"] is None:
        return "$" + number(value["mean"]) + "$"
    return "$" + number(value["mean"]) + r"\pm" + number(value["sample_sd"]) + "$"


def write_latex(summary: dict, out: Path) -> None:
    lines = ["% Generated from completed evaluation files; mean +/- sample SD across seeds.",
             "% Forecast MAE is in original OT data units, whose physical unit is not assumed.",
             "% MNIST has no forecast task; reconstruction uses declared dataset preprocessing.",
             "% Completion status: " + summary["status"], r"\begin{tabular}{lrlrr}", r"\toprule",
             r"Dataset & $d$ & Encoder & Reconstruction MSE & Forecast MAE \\", r"\midrule"]
    for row in summary["native_rows"]:
        dataset = "MNIST" if row["dataset"] == "mnist" else "ETTh1"
        name = {"mlp": "MLP", "cnn": "CNN", "transformer": "Transformer"}[row["model"]]
        forecast = latex_stat(row["forecast_mae_raw"]) if row["dataset"] == "etth1" else "---"
        lines.append(f"{dataset} & {row['latent_dim']} & {name} & {latex_stat(row['native_mse'])} & {forecast} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "results_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_markdown(summary: dict, out: Path) -> None:
    complete = summary["status"] == "complete"
    status = "COMPLETE" if complete else "PARTIAL — do not describe this run as complete"
    lines = ["# Trained deterministic autoencoder baseline", "", f"**Status: {status}.**",
             f"Verified artifacts: {summary['completed_ae_models']}/60 completed autoencoders, "
             f"{summary['completed_evaluation_groups']}/20 evaluated groups, and "
             f"{summary['completed_forecast_heads']}/30 completed frozen-encoder forecast heads.", "",
             "These are actual independently trained MLP, CNN, and Transformer autoencoders on MNIST and ETTh1. "
             "VAE and JEPA training are not included. All means below aggregate held-out test metrics; "
             "each ± quantity is the **sample standard deviation across training seeds**, not a confidence interval, "
             "not variability across individual test examples, and not a temporal block-bootstrap interval.", ""]
    if summary["forecast_assessment"]:
        lines += ["**Primary forecasting finding:** " + summary["forecast_assessment"], ""]
    if summary["problems"]:
        lines += ["Incomplete or inconsistent artifacts:", ""] + [f"- {p}" for p in summary["problems"]] + [""]
    config, provenance = summary["config"], summary["provenance"]
    lines += ["## Run and measurement conditions", "",
              f"- Seeds: `{config.get('seeds', list(SEEDS))}`; latent dimensions: `{config.get('latent_dimensions', list(DIMENSIONS))}`.",
              f"- AE budget: {config.get('ae_epochs', 'unknown')} epochs; batch size {config.get('batch_size', 'unknown')}; "
              f"{config.get('optimizer', 'unknown')} learning rate {config.get('learning_rate', 'unknown')}; "
              f"{config.get('hyperparameter_search_candidates', 'unknown')} hyperparameter candidate(s).",
              "- AE checkpoint selection uses validation reconstruction MSE. Forecast heads use frozen best-validation encoders and validation MAE for head selection. Test data do not select checkpoints or maps.",
              "- Every decoder consumes only the single latent vector. Decoder architecture is shared across model families, with separately trained weights.",
              "- ETTh1 input: 96 observed hourly values of seven channels. Forecast target: the next 96 hourly OT values. Raw OT units are left as the dataset's original units; no Celsius/kW label is assumed.",
              "- ETTh1 reconstruction histories lie wholly within their raw-data split. Forecast targets lie wholly within their split; validation/test forecasts can use already observed history before the split boundary. Scalers use training records only.",
              f"- Runtime device: `{provenance.get('gpu') or provenance.get('device', 'unknown')}`; PyTorch `{provenance.get('torch', 'unknown')}`; CUDA `{provenance.get('cuda', 'unknown')}`.",
              f"- Sum of recorded AE fit times: {summary['training_seconds_total'] / 60:.2f} minutes; forecast-head fit times: {summary['forecast_seconds_total'] / 60:.2f} minutes. These exclude evaluation and reporting, and are not total end-to-end wall time.",
              "- [Run configuration](../config.json), [provenance](../provenance.json), [dataset manifest](../data_manifest.json), and [machine-readable summary](summary.json) retain the exact settings and source information.", "",
              "## Native reconstruction and forecasting", "",
              "Reconstruction MSE uses normalized [0,1] pixels for MNIST and standardized seven-channel histories for ETTh1. "
              "The two reconstruction columns therefore have different units across datasets. Forecasting has a separate target and head.", "",
              "| Dataset | d | Encoder | Seeds | Native reconstruction MSE | Forecast MAE, standardized | Forecast MAE, original OT units |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for row in summary["native_rows"]:
        forecast = format_stat(row["forecast_mae_standardized"]) if row["dataset"] == "etth1" else "not applicable"
        raw = format_stat(row["forecast_mae_raw"]) if row["dataset"] == "etth1" else "not applicable"
        lines.append(f"| {row['dataset']} | {row['latent_dim']} | {LABELS[row['model']]} | {row['native_mse']['n']} | "
                     f"{format_stat(row['native_mse'])} | {forecast} | {raw} |")
    lines += ["", "Forecast baselines are deterministic on this fixed test set; their repetition in multiple group files does not create additional seed replicates.", "",
              "| ETTh1 baseline | Standardized MAE | MAE in original OT units | Consistent across group files |",
              "|---|---:|---:|---|"]
    for name, entry in summary["forecast_baselines"].items():
        metrics = entry["metrics"]
        lines.append(f"| {name} | {metrics['standardized']['mae']:.6g} | {metrics['raw']['mae']:.6g} | {entry['same_test_value_across_groups']} |"
                     if metrics else f"| {name} | not run | not run | n/a |")
    lines += ["", "![Native reconstruction and forecasting](native_reconstruction_forecasting.png)", "",
              "## Parameter and noncollapse checks", "",
              "Effective rank and covariance spectra depend on latent scaling. Numerical rank is a tolerance-based matrix diagnostic, "
              "not proof of a physical manifold dimension or a guarantee that all information was preserved.", "",
              "| Dataset | d | Encoder | Encoder parameters | Decoder parameters | Difference from Transformer budget | Effective rank | Numerical rank | AE best epoch |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["native_rows"]:
        params = row["parameters"] or {}
        reference = next(r for r in summary["native_rows"] if r["dataset"] == row["dataset"] and r["latent_dim"] == row["latent_dim"] and r["model"] == "transformer")
        denom = (reference["parameters"] or {}).get("encoder")
        difference = f"{100 * (params['encoder'] / denom - 1):+.2f}%" if denom and params else "unknown"
        lines.append(f"| {row['dataset']} | {row['latent_dim']} | {LABELS[row['model']]} | {params.get('encoder', 'unknown')} | "
                     f"{params.get('decoder', 'unknown')} | {difference} | {format_stat(row['effective_rank'])} | "
                     f"{format_stat(row['numerical_rank'])} | {format_stat(row['best_ae_epoch'])} |")
    lines += ["", "## All six directed alignment maps", "",
              "Maps are fitted on paired training codes. Affine ridge strength is selected by validation coordinate MSE. "
              "CKA is a descriptive similarity score, not an alignment map. Ratios divide each seed's cross-decoding MSE by "
              "the destination decoder's native MSE before averaging across seeds; 1 is the destination native error level. "
              "A ratio below 1 is possible: a mapped source code can work better with the destination decoder than that decoder's "
              "own approximate encoder code. This is an operational reconstruction result, not proof of a better or equivalent manifold.", "",
              "| Dataset | d | Direction | Linear CKA | Identity cross/native | Procrustes cross/native | Affine cross/native | Shuffled affine cross/native | Constant-code cross/native |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, dim, (source, target) in itertools.product(DATASETS, DIMENSIONS, PAIRS):
        entries = {r["method"]: r for r in summary["alignment_rows"] if r["dataset"] == dataset and r["latent_dim"] == dim
                   and r["source"] == source and r["target"] == target}
        cells = [format_stat(entries[m]["cross_native_ratio"]) for m in METHODS]
        lines.append(f"| {dataset} | {dim} | {source} → {target} | {format_stat(entries['affine']['linear_cka'])} | " + " | ".join(cells) + " |")
    lines += ["", "![Cross-decoding ratios at d=32](alignment_cross_native_ratios.png)", "",
              "## Forecast-head transfer", "",
              "The destination forecast head remains frozen. These are ratios to that head's native standardized MAE, computed per seed. "
              "They test compatibility for a forecasting readout rather than equivalence of the full latent geometry.", "",
              "| d | Direction | Identity/native | Procrustes/native | Affine/native | Shuffled affine/native | Constant-code/native |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for dim, (source, target) in itertools.product(DIMENSIONS, PAIRS):
        entries = {r["method"]: r for r in summary["forecast_transfer_rows"] if r["latent_dim"] == dim and r["source"] == source and r["target"] == target}
        lines.append(f"| {dim} | {source} → {target} | " + " | ".join(format_stat(entries[m]["transfer_native_ratio"]) for m in METHODS) + " |")
    lines += ["", "## Descriptive findings", ""]
    for dataset, dim in itertools.product(DATASETS, DIMENSIONS):
        rows = [r for r in summary["native_rows"] if r["dataset"] == dataset and r["latent_dim"] == dim and r["native_mse"]["mean"] is not None]
        if rows:
            best = min(rows, key=lambda r: r["native_mse"]["mean"])
            lines.append(f"- {dataset}, d={dim}: the smallest mean native reconstruction MSE is {LABELS[best['model']]} "
                         f"({format_stat(best['native_mse'])}). This ranks these runs under the fixed training budget; no significance test is asserted.")
    for dataset in DATASETS:
        count = improved = 0
        for source, target in PAIRS:
            entries = {r["method"]: r for r in summary["alignment_rows"] if r["dataset"] == dataset and r["latent_dim"] == 32 and r["source"] == source and r["target"] == target}
            identity, affine = entries["identity"]["cross_mse"]["mean"], entries["affine"]["cross_mse"]["mean"]
            if identity is not None and affine is not None:
                count += 1
                improved += int(affine < identity)
        if count:
            lines.append(f"- {dataset}, d=32: affine alignment lowers mean cross-decoding MSE relative to directly swapping raw codes in {improved}/{count} evaluated directions.")
    if summary["forecast_assessment"]:
        lines.append("- " + summary["forecast_assessment"])
    lines += ["", "## Fixed examples and interpretation limits", ""]
    if "mnist_native_examples.png" in summary["artifacts"]:
        lines += ["![Fixed MNIST reconstruction examples](mnist_native_examples.png)", ""]
    if "etth1_forecast_examples_and_leads.png" in summary["artifacts"]:
        lines += ["![Fixed ETTh1 example and all-origin lead errors](etth1_forecast_examples_and_leads.png)", ""]
    lines += ["The displayed examples are the first saved test examples from seed 11 and d=32, not examples chosen for favorable error. "
              "An individual trajectory is not representative evidence for the full test set; the aggregate tables and lead-time curves use all evaluated test examples.", "",
              "This run measures reconstruction, forecasting, representation similarity, and operational cross-model transfer. "
              "It does not identify a ground-truth physical manifold or prove that the learned spaces are isometric, invertibly equivalent, "
              "or geometrically aligned everywhere. No learned decoder-metric or geodesic comparison is reported by this script. "
              "A linear map can miss nonlinear correspondence; successful transfer through one readout does not establish universal interchangeability.", "",
              "Five initialization seeds on one fixed split do not measure variation over datasets or temporal regimes. ETTh1 origins overlap; "
              "the current report does not compute block confidence intervals. The single optimization configuration and common fixed AE budget "
              "also limit architecture-wide conclusions. VAE, JEPA, Tiny ImageNet, physical-system identification, and extensive hyperparameter searches remain unrun.", "",
              "Raw per-example records, code arrays, fitted maps, checkpoints, histories, and evaluation files remain in the parent run directory. "
              "Undefined CKA/empty aggregates stay undefined; missing groups are never converted into successful results.", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def forecast_assessment(summary: dict) -> str | None:
    rows = [r for r in summary["native_rows"] if r["dataset"] == "etth1" and r["forecast_mae_raw"]["mean"] is not None]
    persistence = summary["forecast_baselines"]["persistence"]["metrics"]
    seasonal = summary["forecast_baselines"]["daily_seasonal"]["metrics"]
    if not rows or not persistence or not seasonal:
        return None
    naive = persistence["raw"]["mae"], seasonal["raw"]["mae"]
    means = [r["forecast_mae_raw"]["mean"] for r in rows]
    comparison = (f"Configuration-mean MAE ranges from {min(means):.4g} to {max(means):.4g}, "
                  f"versus persistence {naive[0]:.4g} and daily seasonal {naive[1]:.4g}, "
                  "all in the original OT data units.")
    if all(value > max(naive) for value in means):
        return (f"All {len(rows)} evaluated architecture/dimension configurations have worse mean forecast MAE "
                "than both persistence and daily seasonal repetition. " + comparison +
                " This run does not establish a forecasting advantage for the frozen-autoencoder approach, "
                "and history reconstruction performance does not establish forecasting usefulness.")
    count = sum(value < min(naive) for value in means)
    return (f"{count}/{len(rows)} evaluated configurations have lower mean forecast MAE than both explicit naive baselines. "
            + comparison + " These descriptive comparisons are not significance tests.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=HERE / "runs" / "ae_baseline_20261003")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"No run directory: {run_dir}")
    collected = collect(run_dir)
    summary = aggregate(collected)
    summary.update({key: collected[key] for key in (
        "status", "completed_evaluation_groups", "completed_ae_models", "completed_forecast_heads",
        "problems", "config", "provenance", "progress", "training_records")})
    summary.update({"generated_utc": datetime.now(timezone.utc).isoformat(), "run_directory": str(run_dir),
        "report_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "aggregation": "mean and sample SD (ddof=1) of test metrics across training seeds; no confidence intervals",
        "ratio_convention": "average per-seed cross/readout-native ratios; destination native denominator",
        "plot_versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "training_seconds_total": sum(r["elapsed_seconds"] or 0 for r in collected["training_records"] if r["completed"]),
        "forecast_seconds_total": sum(metric_path(r, "forecast_head", "elapsed_seconds") or 0 for r in collected["training_records"] if r["completed"]),
        "artifacts": []})
    summary["forecast_assessment"] = forecast_assessment(summary)
    out = run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    native_figure(summary, out, summary["artifacts"])
    alignment_figure(summary, out, summary["artifacts"])
    example_figures(collected, summary, out, summary["artifacts"])
    write_latex(summary, out)
    write_markdown(summary, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "completed_ae_models": summary["completed_ae_models"],
                      "completed_evaluation_groups": summary["completed_evaluation_groups"],
                      "completed_forecast_heads": summary["completed_forecast_heads"],
                      "report": str(out / "REPORT.md"), "figures": summary["artifacts"]}, indent=2))


if __name__ == "__main__":
    main()
