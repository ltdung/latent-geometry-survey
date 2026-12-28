"""Exploratory semantic audit of archived frozen codes; no encoder training.

All regressions fit training rows, and validation target MSE selects ridge.
The already-inspected test split is used for exploratory measurement only.
Run from any directory; requires only NumPy and the existing neural artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
from datetime import datetime, timezone

os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
NEURAL = HERE.parent / "neural"
ARCHS = ("mlp", "cnn", "transformer")
SPLITS = ("train", "val", "test")
METHODS = ("identity", "procrustes", "affine", "shuffled_affine", "constant_code")
RIDGES = (1e-6, 1e-3, 0.1, 1.0)
PAIR_SEED = 20261004


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_targets(dataset, prepared):
    """Derive references independently of the models and check source pairing."""
    path = prepared / f"{dataset}.npz"
    manifest = json.loads(path.with_name(f"{dataset}_manifest.json").read_text(encoding="utf-8"))
    archive_hash = digest(path)
    require(archive_hash == manifest["archive"]["sha256"], f"Prepared {dataset} hash mismatch")
    sources = {str(path): archive_hash}
    ids, raw, labels = {}, {}, {}
    with np.load(path, allow_pickle=False) as data:
        for split in SPLITS:
            ids[split] = data[f"ids_{split}"].copy()
            require(len(np.unique(ids[split])) == len(ids[split]), "Repeated within-split IDs")
        require(len(np.unique(np.concatenate(list(ids.values())))) == sum(map(len, ids.values())),
                "Train/validation/test IDs overlap")
        if dataset == "mnist":
            for split in SPLITS:
                labels[split] = data[f"labels_{split}"].copy()
                raw[split] = np.eye(10)[labels[split]]
            mean, scale = np.zeros(10), np.ones(10)
            names = [f"digit_{i}" for i in range(10)]
            description = "Named digit one-hot targets, W=I; real-valued readout scores, not probabilities."
            source_check = "Prepared archive SHA-256 and saved code labels/IDs checked; labels are external to encoders."
        else:
            csv_path = prepared.parent / "raw" / "etth1" / "ETTh1.csv"
            receipt = json.loads(csv_path.with_name(csv_path.name + ".download.json").read_text(encoding="utf-8"))
            sources[str(csv_path)] = digest(csv_path)
            require(sources[str(csv_path)] == receipt["sha256"], "Raw sensor CSV hash mismatch")
            with csv_path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            ot = np.array([float(row["OT"]) for row in rows])
            # Hourly spacing is a source-data property checked directly here.
            times = np.array([np.datetime64(row["date"], "s") for row in rows])
            require(np.all(np.diff(times).astype("timedelta64[s]").astype(int) == 3600), "Nonhourly records")
            t = np.arange(96, dtype=np.float64)
            t -= t.mean()
            for split in SPLITS:
                windows = ot[ids[split][:, None] + np.arange(96)[None, :]]
                restored = data[f"x_{split}"][:, :, -1].astype(np.float64) * float(data["ot_std"]) + float(data["ot_mean"])
                require(np.allclose(windows, restored, atol=3e-6, rtol=1e-7), "Raw/prepared OT histories differ")
                raw[split] = np.column_stack((windows[:, -1], windows.mean(axis=1), windows @ t / (t @ t)))
            mean, scale = raw["train"].mean(axis=0), raw["train"].std(axis=0)
            require(np.all(scale > 0), "Degenerate semantic reference")
            names = ["OT_last", "OT_history_mean", "OT_history_slope_per_hour"]
            description = "Observed 96-hour OT summaries; training-window target SD scaling; not hidden state or forecasting."
            source_check = "Raw CSV hash, hourly spacing, and all source OT histories checked against inverse-scaled prepared data."
    targets = {s: (raw[s] - mean) / scale for s in SPLITS}
    return dict(dataset=dataset, ids=ids, targets=targets, labels=labels, raw=raw,
                mean=mean, scale=scale, names=names, description=description,
                source_check=source_check, sources=sources)


def make_pairs(target):
    rng = np.random.default_rng(PAIR_SEED)
    n = len(target["targets"]["test"])
    if target["dataset"] == "mnist":
        labels = target["labels"]["test"]
        # Equal counts in the two strata: this is not a population-weighted average.
        left, right = [], []
        for same in (True, False):
            for _ in range(2500):
                i = int(rng.integers(n))
                candidates = np.flatnonzero((labels == labels[i]) if same else (labels != labels[i]))
                candidates = candidates[candidates != i]
                left.append(i)
                right.append(int(rng.choice(candidates)))
        return np.array(left), np.array(right)
    a = rng.integers(n, size=5000)
    return a, (a + rng.integers(1, n, size=5000)) % n


def fit_probe(train_x, train_y, val_x, val_y):
    x = np.asarray(train_x, dtype=np.float64)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    xc = (x - center) / scale
    ymean = train_y.mean(axis=0)
    gram, cross = xc.T @ xc / len(x), xc.T @ (train_y - ymean) / len(x)
    candidates = []
    for penalty in RIDGES:
        beta = np.linalg.solve(gram + penalty * np.eye(x.shape[1]), cross)
        matrix = beta / scale[:, None]
        bias = ymean - center @ matrix
        value = float(np.mean((val_x @ matrix + bias - val_y) ** 2))
        candidates.append((value, penalty, matrix, bias))
    loss, ridge, matrix, bias = min(candidates, key=lambda row: row[0])
    return dict(matrix=matrix, bias=bias, center=center, scale=scale, ridge=ridge,
                validation_mse=loss, validation_grid=[dict(ridge=r[1], mse=r[0]) for r in candidates])


def predict(probe, codes):
    return np.asarray(codes, dtype=np.float64) @ probe["matrix"] + probe["bias"]


def distances(values, pairs):
    i, j = pairs
    return np.linalg.norm(values[i] - values[j], axis=1)


def metrics(prediction, target, pairs):
    truth = target["targets"]["test"]
    require(prediction.shape == truth.shape and np.isfinite(prediction).all(), "Invalid predictions")
    error = prediction - truth
    sample_mse = (error ** 2).mean(axis=1)
    measured, reference = distances(prediction, pairs), distances(truth, pairs)
    pair_error = np.abs(measured - reference)
    result = dict(semantic_mse=float(sample_mse.mean()), per_target_mse=(error ** 2).mean(axis=0).tolist(),
                  per_target_raw_mae=np.abs(error * target["scale"]).mean(axis=0).tolist(),
                  sample_mse_p95=float(np.percentile(sample_mse, 95)),
                  pair_distance_mae=float(pair_error.mean()), reference_mean_distance=float(reference.mean()),
                  pair_distance_relative_mae=float(pair_error.mean() / reference.mean()))
    if target["dataset"] == "mnist":
        labels = target["labels"]["test"]
        selected = prediction.argmax(axis=1)
        recalls = [float(np.mean(selected[labels == digit] == digit)) for digit in range(10)]
        result.update(accuracy=float(np.mean(selected == labels)), balanced_accuracy=float(np.mean(recalls)),
                      per_digit_accuracy=recalls, worst_digit_accuracy=min(recalls),
                      same_class_distance_mae=float(pair_error[:2500].mean()),
                      different_class_distance_mae=float(pair_error[2500:].mean()))
    else:
        result["chronological_fifths_mse"] = [float(v.mean()) for v in np.array_split(sample_mse, 5)]
        result["worst_chronological_fifth_mse"] = max(result["chronological_fifths_mse"])
    return result, sample_mse


def audit_group(group, output, target, pairs):
    group_out = output / group.parent.parent.name / group.parent.name / group.name
    group_out.mkdir(parents=True, exist_ok=False)
    dataset, dimension, seed = group.parent.parent.name, int(group.parent.name[1:]), int(group.name[4:])
    paths = {name: group / name for name in ("codes.npz", "alignment_maps.npz", "evaluation.json")}
    input_hashes = {name: digest(path) for name, path in paths.items()}
    result = dict(dataset=dataset, dimension=dimension, seed=seed, input_hashes=input_hashes,
                  native={}, transfer={}, shared_coordinates={}, controls={})
    saved, errors = {}, {}
    preds, probes = {}, {}
    with np.load(paths["codes.npz"], allow_pickle=False) as codes, np.load(paths["alignment_maps.npz"], allow_pickle=False) as maps:
        for split in SPLITS:
            require(np.array_equal(codes[f"ids_{split}"].astype(np.int64), target["ids"][split]), "Code/reference row pairing mismatch")
            if dataset == "mnist":
                require(np.array_equal(codes[f"labels_{split}"], target["labels"][split]), "Code/reference label mismatch")
        for arch in ARCHS:
            probe = fit_probe(codes[f"{arch}_train"], target["targets"]["train"],
                              codes[f"{arch}_val"], target["targets"]["val"])
            probes[arch] = probe
            preds[arch] = predict(probe, codes[f"{arch}_test"])
            values, per_sample = metrics(preds[arch], target, pairs)
            values.update(ridge=probe["ridge"], validation_mse=probe["validation_mse"], validation_grid=probe["validation_grid"])
            result["native"][arch] = values
            errors[f"native__{arch}"] = per_sample
            for key in ("matrix", "bias", "center", "scale"):
                saved[f"probe__{arch}__{key}"] = probe[key]
            saved[f"native__{arch}"] = preds[arch]
            if dataset == "mnist":
                permuted = np.roll(preds[arch], shift=1, axis=1)
                values, _ = metrics(permuted, target, pairs)
                values["distance_max_change_from_native"] = float(np.max(np.abs(distances(preds[arch], pairs) - distances(permuted, pairs))))
                require(values["distance_max_change_from_native"] < 1e-12, "Class permutation must preserve score distances")
                result["controls"][f"{arch}_cyclic_semantic_permutation"] = values
        truth = target["targets"]["test"]
        for a, source in enumerate(ARCHS):
            for dest in ARCHS[a + 1:]:
                sa, sb = preds[source], preds[dest]
                i, j = pairs
                anchored_distance_error = np.abs(np.linalg.norm(sa[i] - sb[j], axis=1) - distances(truth, pairs))
                bound = np.linalg.norm(sa[i] - truth[i], axis=1) + np.linalg.norm(sb[j] - truth[j], axis=1)
                excess = float(np.max(anchored_distance_error - bound))
                require(excess < 1e-10, "Pointwise external-anchor triangle bound violated")
                result["shared_coordinates"][f"{source}__{dest}"] = dict(
                    same_input_disagreement_mse=float(np.mean((sa - sb) ** 2)),
                    cross_model_pair_distance_mae=float(anchored_distance_error.mean()),
                    triangle_bound_max_excess=excess)
        for source in ARCHS:
            for dest in ARCHS:
                if source == dest:
                    continue
                pair = f"{source}__to__{dest}"
                result["transfer"][pair] = {}
                for method in METHODS:
                    key = f"{pair}__{method}"
                    # Maps act on RAW archived codes. The probe's scaling is already folded into its coefficients.
                    transported = np.asarray(codes[f"{source}_test"], dtype=np.float64) @ maps[f"{key}__matrix"] + maps[f"{key}__bias"]
                    pred = predict(probes[dest], transported)
                    values, per_sample = metrics(pred, target, pairs)
                    values["destination_native_semantic_mse"] = result["native"][dest]["semantic_mse"]
                    values["semantic_mse_excess_over_destination"] = values["semantic_mse"] - values["destination_native_semantic_mse"]
                    values["destination_prediction_disagreement_mse"] = float(np.mean((pred - preds[dest]) ** 2))
                    transport_bound = np.linalg.norm(pred - preds[dest], axis=1) + np.linalg.norm(preds[dest] - truth, axis=1)
                    require(np.all(np.linalg.norm(pred - truth, axis=1) <= transport_bound + 1e-10), "Transport triangle inequality failed")
                    result["transfer"][pair][method] = values
                    errors[key] = per_sample
                    if method == "affine":
                        saved[key] = pred
        const = np.broadcast_to(target["targets"]["train"].mean(axis=0), truth.shape)
        result["controls"]["training_target_mean"], errors["training_target_mean"] = metrics(const, target, pairs)
        require(np.max(distances(const, pairs)) == 0, "Constant predictions should have zero distances")
    saved["test_ids"] = target["ids"]["test"]
    np.savez_compressed(group_out / "readouts_and_predictions.npz", **saved)
    np.savez_compressed(group_out / "per_sample_mse.npz", **errors)
    result["output_hashes"] = {name: digest(group_out / name) for name in ("readouts_and_predictions.npz", "per_sample_mse.npz")}
    save_json(group_out / "metrics.json", result)
    print(f"Audited {dataset}/d{dimension}/seed{seed}: fixed probes and all 6 directed map pairs", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=NEURAL / "runs/ae_baseline_20261003")
    parser.add_argument("--data", type=Path, default=NEURAL / "data/prepared")
    parser.add_argument("--output", type=Path, default=HERE / "results_20261004")
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists: use a new --output to preserve the audit")
    args.output.mkdir(parents=True)
    source = Path(__file__)
    (args.output / "audit_source.py").write_bytes(source.read_bytes())
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    summary = dict(status="running", kind="exploratory_frozen_code_semantic_audit", encoders_retrained=False,
                   source_sha256=digest(source), neural_run=str(args.run.resolve()),
                   config_sha256=digest(args.run / "config.json"), started_utc=datetime.now(timezone.utc).isoformat(),
                   environment=dict(python=platform.python_version(), numpy=np.__version__),
                   probe_policy="Linear ridge, train-code SD scaling, unpenalized intercept; validation target MSE selects lambda; no refit on validation.",
                   ridge_grid=list(RIDGES), pairs_seed=PAIR_SEED, pair_count_per_dataset=5000,
                   caveats=["Already inspected test split: exploratory, not confirmatory.",
                            "Targets cover digit identity or three observed OT summaries only.",
                            "Linear probe failure is not proof that information is absent.",
                            "ETTh1 target scales are training-window SDs, not established physical tolerances.",
                            "Correlated OT summaries can double-weight related distinctions.",
                            "Overlapping sensor histories and repeated pairs are dependent; no confidence interval is claimed.",
                            "No unseen-condition, perturbation, hidden-state, causal, or VAE/JEPA test is performed."],
                   targets={}, groups=[])
    save_json(args.output / "summary.json", summary)
    for dataset in ("mnist", "etth1"):
        target = build_targets(dataset, args.data)
        pairs = make_pairs(target)
        refs = {}
        for split in SPLITS:
            refs[f"ids_{split}"] = target["ids"][split]
            refs[f"target_{split}"] = target["targets"][split]
            if dataset == "mnist":
                refs[f"labels_{split}"] = target["labels"][split]
        refs.update(target_mean=target["mean"], target_scale=target["scale"], pair_left=pairs[0], pair_right=pairs[1])
        refs_path = args.output / f"{dataset}_references.npz"
        np.savez_compressed(refs_path, **refs)
        summary["targets"][dataset] = dict(names=target["names"], description=target["description"],
            source_check=target["source_check"], sources=target["sources"],
            mean=target["mean"].tolist(), scale=target["scale"].tolist(),
            split_counts={s: len(target["ids"][s]) for s in SPLITS}, reference_sha256=digest(refs_path),
            pair_sampling="2500 same-digit and 2500 different-digit pairs; equally weighted strata" if dataset == "mnist" else "5000 random distinct-index pairs; histories may overlap")
        for dimension in config["latent_dimensions"]:
            for seed in config["seeds"]:
                group = args.run / dataset / f"d{dimension}" / f"seed{seed}"
                summary["groups"].append(audit_group(group, args.output, target, pairs))
                save_json(args.output / "summary.json", summary)
    require(len(summary["groups"]) == 20, "Expected the 20 completed neural groups")
    summary.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                   counts=dict(groups=20, semantic_readouts=60, directed_alignment_pairs=120,
                               transferred_readout_evaluations=600), all_assertions_passed=True)
    save_json(args.output / "summary.json", summary)
    print(f"Semantic audit complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
