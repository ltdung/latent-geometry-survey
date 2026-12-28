"""Audit the saved neural benchmark without training or importing torch.

The audit checks every configured group and every per-example error row. It
does not rerun neural inference: reconstruction/forecast means are recomputed
from the saved errors, while map-coordinate errors are independently recomputed
from saved codes and coefficients. Exit codes: 0 passed, 1 failed, 2 incomplete.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time
from datetime import datetime, timezone

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE / "runs" / "ae_baseline_20261003"
SPLITS = ("train", "val", "test")
METHODS = ("identity", "procrustes", "affine", "shuffled_affine", "constant_code")
RIDGE_GRID = (1e-6, 1e-3, 0.1, 1.0)
MEAN_ATOL = 1e-7


def file_hash(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(value: np.ndarray) -> str:
    original_shape = value.shape
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(original_shape)).encode("ascii"))
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite_tree(value) -> bool:
    if isinstance(value, dict):
        return all(finite_tree(child) for child in value.values())
    if isinstance(value, list):
        return all(finite_tree(child) for child in value)
    return not isinstance(value, float) or math.isfinite(value)


class Audit:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir.resolve()
        self.started = time.perf_counter()
        self.result = {
            "schema_version": 1,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "run_directory": str(self.run_dir),
            "status": "running",
            "checks_passed": 0,
            "errors": [],
            "hashes": {},
            "groups": {},
            "coverage": {
                "group_sampling": "all configured groups; no numeric sampling",
                "mean_absolute_tolerance": MEAN_ATOL,
                "relative_tolerance_for_reported_means": 0,
                "neural_inference_rerun": False,
                "limitation": "Checkpoint hashes and archived results are audited; this does not independently rerun neural inference or prove runtime code provenance.",
            },
        }

    def check(self, condition, name: str, detail=None) -> bool:
        if bool(condition):
            self.result["checks_passed"] += 1
            return True
        error = {"check": name}
        if detail is not None:
            error["detail"] = str(detail)
        self.result["errors"].append(error)
        return False

    def close(self, actual, expected, name: str, atol=MEAN_ATOL) -> float:
        actual, expected = np.asarray(actual), np.asarray(expected)
        valid = actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
        discrepancy = float(np.max(np.abs(actual - expected), initial=0)) if valid else float("inf")
        self.check(valid and discrepancy <= atol, name,
                   f"max absolute discrepancy {discrepancy:.12g}; tolerance {atol:.12g}")
        return discrepancy

    def hashed(self, path: Path, expected: str | None = None, expected_bytes=None) -> str:
        digest = file_hash(path)
        label = str(path.resolve())
        self.result["hashes"][label] = {"sha256": digest, "bytes": path.stat().st_size}
        if expected is not None:
            self.check(digest == expected, label + " SHA-256", f"expected {expected}; got {digest}")
        if expected_bytes is not None:
            self.check(path.stat().st_size == expected_bytes, label + " byte length")
        return digest

    def stage(self, name: str, function, *args):
        try:
            return function(*args)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AssertionError, csv.Error) as error:
            self.check(False, name, f"{type(error).__name__}: {error}")
            return None

    def finish(self, incomplete=False) -> dict:
        self.result["status"] = "incomplete" if incomplete else ("failed" if self.result["errors"] else "passed")
        self.result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self.result["elapsed_seconds"] = time.perf_counter() - self.started
        self.result["checks_failed"] = len(self.result["errors"])
        target = self.run_dir / "verification.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(temporary, target)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.1)
        return self.result


def audit_provenance(audit: Audit, config: dict) -> dict:
    provenance = read_json(audit.run_dir / "provenance.json")
    audit.hashed(audit.run_dir / "provenance.json")
    audit.hashed(audit.run_dir / "config.json", provenance["config_sha256"])
    for name, digest in provenance["source_sha256"].items():
        audit.hashed(HERE / name, digest)
    initial = provenance.get("initial_source_sha256", provenance["source_sha256"])
    events = provenance.get("maintenance_events", [])
    event_text = json.dumps(events)
    changed = {}
    for name, original in initial.items():
        current = provenance["source_sha256"].get(name)
        if current != original:
            changed[name] = {"initial_sha256": original, "effective_sha256": current}
            audit.check(bool(events) and original in event_text and current in event_text,
                        f"{name} has documented provenance change")
    audit.result["source_provenance"] = {
        "initial_source_sha256": initial,
        "effective_source_sha256": provenance["source_sha256"],
        "changed_sources": changed,
        "maintenance_events": events,
        "interpretation": "Effective hashes match current files. Attribution of an edited file to runtime depends on the retained maintenance evidence, not on cryptographic proof of executed code.",
    }
    audit.hashed(Path(__file__).resolve())
    audit.check(config["ae_epochs"] == 30, "Configured 30-epoch AE budget")
    return provenance


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, data_type, dimensions = struct.unpack(">HBB", stream.read(4))
        if magic != 0 or data_type != 8:
            raise ValueError("Invalid IDX header")
        shape = struct.unpack(">" + "I" * dimensions, stream.read(4 * dimensions))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def audit_data(audit: Audit, dataset: str, manifest: dict, data_root: Path, provenance: dict) -> dict:
    info = manifest["datasets"][dataset]
    audit.check(info["preparation_script_sha256"] == provenance["source_sha256"]["data.py"],
                f"{dataset} data preparation source")
    archive = info["archive"]
    archive_path = data_root / archive["path"]
    audit.hashed(archive_path, archive["sha256"], archive["bytes"])
    arrays = {}
    with np.load(archive_path, allow_pickle=False) as stored:
        audit.check(set(stored.files) == set(info["arrays"]), f"{dataset} prepared array inventory")
        for key, expected in info["arrays"].items():
            value = stored[key]
            audit.check(list(value.shape) == expected["shape"] and str(value.dtype) == expected["dtype"],
                        f"{dataset}/{key} prepared shape and dtype")
            audit.check(array_hash(value) == expected["sha256"], f"{dataset}/{key} array SHA-256")
            audit.check(np.isfinite(value).all(), f"{dataset}/{key} finite")
            arrays[key] = value
    raw_dir = data_root / "raw" / dataset
    for receipt in info["sources"].values():
        source_path = raw_dir / receipt["path"]
        audit.hashed(source_path, receipt["sha256"], receipt["bytes"])
        if "expected_md5" in receipt:
            audit.check(file_hash(source_path, "md5") == receipt["expected_md5"] == receipt["actual_md5"],
                        f"{dataset}/{receipt['path']} published MD5")
    for prefix in ("ids_", "forecast_ids_"):
        if prefix + "train" not in arrays:
            continue
        joined = np.concatenate([arrays[prefix + split] for split in SPLITS])
        audit.check(len(np.unique(joined)) == len(joined), f"{dataset}/{prefix} IDs unique and splits disjoint")
    for split in SPLITS:
        audit.check(len(arrays[f"ids_{split}"]) == len(arrays[f"x_{split}"]), f"{dataset}/{split} ID count")
    if dataset == "mnist":
        normalization = info["normalization"]
        audit.check(normalization["fit_on_data"] is False, "MNIST fixed normalization")
        train_images = _read_idx(raw_dir / "train-images-idx3-ubyte.gz")
        train_labels = _read_idx(raw_dir / "train-labels-idx1-ubyte.gz")
        test_images = _read_idx(raw_dir / "t10k-images-idx3-ubyte.gz")
        test_labels = _read_idx(raw_dir / "t10k-labels-idx1-ubyte.gz")
        for split in SPLITS:
            images, labels = (test_images, test_labels) if split == "test" else (train_images, train_labels)
            ids = arrays[f"ids_{split}"] - (60000 if split == "test" else 0)
            audit.check(np.all((ids >= 0) & (ids < len(images))), f"MNIST {split} official IDs")
            audit.check(np.array_equal(arrays[f"labels_{split}"], labels[ids]), f"MNIST {split} labels match source IDs")
            match = True
            for start in range(0, len(ids), 2048):
                expected = images[ids[start:start + 2048], None].astype(np.float32) / 255.0
                match &= np.array_equal(arrays[f"x_{split}"][start:start + 2048], expected)
            audit.check(match, f"MNIST {split} all images equal source / 255")
            audit.check(np.bincount(arrays[f"labels_{split}"], minlength=10).tolist() == info["class_counts"][split],
                        f"MNIST {split} class counts")
        audit.check([len(arrays[f"ids_{s}"]) for s in SPLITS] == [50000, 10000, 10000], "MNIST full split counts")
    elif dataset == "etth1":
        with (raw_dir / info["sources"]["data"]["path"]).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        values = np.array([[float(row[column]) for column in info["columns"]] for row in rows], dtype=np.float64)
        audit.check(len(values) == info["record_count"], "ETTh1 raw record count")
        normalization = info["normalization"]
        begin, end = normalization["fit_record_interval"]
        audit.check([begin, end] == info["split_windows"]["train"]["record_interval"], "ETTh1 normalization uses training record interval")
        mean = values[begin:end].mean(axis=0)
        std = values[begin:end].std(axis=0, ddof=normalization["standard_deviation_ddof"])
        for label, actual, expected in (
            ("stored channel mean", arrays["channel_mean"], mean),
            ("stored channel std", arrays["channel_std"], std),
            ("manifest mean", normalization["mean"], mean),
            ("manifest std", normalization["std"], std),
            ("OT mean", arrays["ot_mean"], mean[-1]),
            ("OT std", arrays["ot_std"], std[-1]),
        ):
            audit.close(actual, expected, "ETTh1 " + label, atol=1e-12)
        audit.check(np.all(std > 0), "ETTh1 positive standard deviations")
        signal = ((values - mean) / std).astype(np.float32)
        history, horizon = info["history"], info["horizon"]
        target_intervals = []
        for split in SPLITS:
            bounds = info["split_windows"][split]
            begin, end = bounds["record_interval"]
            starts, origins = arrays[f"ids_{split}"], arrays[f"forecast_ids_{split}"]
            audit.check(np.array_equal(starts, np.arange(begin, end - history + 1)), f"ETTh1 {split} reconstruction IDs/partition")
            audit.check(np.array_equal(origins, np.arange(max(begin, history), end - horizon + 1)), f"ETTh1 {split} forecast IDs/target partition")
            audit.check(len(starts) == bounds["reconstruction_count"] and len(origins) == bounds["forecast_count"], f"ETTh1 {split} manifest counts")
            target_intervals.append((int(origins[0]), int(origins[-1]) + horizon))
            for key, positions, width, channel in (
                (f"x_{split}", starts, history, None),
                (f"forecast_x_{split}", origins - history, history, None),
                (f"forecast_y_{split}", origins, horizon, -1),
            ):
                match = True
                for first in range(0, len(positions), 1024):
                    indices = positions[first:first + 1024, None] + np.arange(width)
                    expected = signal[indices] if channel is None else signal[indices, channel]
                    match &= np.array_equal(arrays[key][first:first + 1024], expected)
                audit.check(match, f"ETTh1 {key} all windows match normalized raw records")
        audit.check(all(left[1] <= right[0] for left, right in zip(target_intervals, target_intervals[1:])),
                    "ETTh1 forecast target record partitions disjoint")
    else:
        raise ValueError(f"Unsupported dataset normalizer audit: {dataset}")
    return arrays


def audit_training(audit: Audit, directory: Path, config: dict, arrays: dict, seed: int, head=False) -> dict:
    training = read_json(directory / "training.json")
    history = read_json(directory / "history.json")
    label = str(directory.relative_to(audit.run_dir))
    audit.hashed(directory / "training.json")
    audit.hashed(directory / "history.json")
    audit.hashed(directory / training["checkpoint"], training["checkpoint_sha256"])
    audit.check(finite_tree(training), label + " finite training record")
    audit.check(training["status"] == "completed", label + " training completed")
    audit.check(history == training["history"], label + " history agrees with training record")
    count = training["epochs_executed"]
    audit.check(len(history) == count and [row["epoch"] for row in history] == list(range(1, count + 1)), label + " contiguous epoch history")
    max_epochs = config["forecast_head_max_epochs"] if head else config["ae_epochs"]
    audit.check(training["max_epochs"] == max_epochs and (1 <= count <= max_epochs if head else count == max_epochs), label + " epoch budget")
    metric = "mae" if head else "mse"
    audit.check(training["selection_metric"] == metric, label + " selection metric")
    audit.check(training["patience"] == (config["forecast_head_patience"] if head else None), label + " patience policy")
    audit.check(training["seed"] == seed + (10000 if head else 0), label + " seed")
    prefix = "forecast_x_" if head else "x_"
    for split, key in (("train", "training_samples"), ("val", "validation_samples")):
        audit.check(training[key] == len(arrays[prefix + split]), label + " " + key)
    expected_steps = count * math.ceil(len(arrays[prefix + "train"]) / config["batch_size"])
    audit.check(training["optimizer_steps"] == expected_steps, label + " optimizer step count")
    best = min(history, key=lambda item: item["validation_" + metric])
    audit.check(training["best_epoch"] == best["epoch"], label + " best-validation epoch")
    audit.close(training["best_validation_value"], best["validation_" + metric], label + " best-validation value", atol=1e-12)
    return training


def stream_errors(audit: Audit, path: Path, expected: dict, ids: np.ndarray, columns: tuple[str, ...], *, raw_std=None) -> dict:
    """Read all rows, enforce per-method ID order/count, and use Kahan sums."""
    identifiers = ids.astype(str)
    state = {key: {"count": 0, "sums": [0.0] * len(columns), "corrections": [0.0] * len(columns)} for key in expected}
    order_ok = numeric_ok = scaling_ok = True
    unexpected = set()
    rows = 0
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "source", "target", "method", *columns}
        audit.check(required <= set(reader.fieldnames or []), str(path.name) + " CSV schema")
        for row in reader:
            rows += 1
            key = (row["source"], row["target"], row["method"])
            if key not in state:
                unexpected.add(key)
                continue
            item = state[key]
            index = item["count"]
            order_ok &= index < len(identifiers) and row["sample_id"] == identifiers[min(index, len(identifiers) - 1)]
            item["count"] += 1
            values = [float(row[column]) for column in columns]
            numeric_ok &= all(math.isfinite(value) and value >= 0 for value in values)
            if raw_std is not None:
                scaling_ok &= abs(values[2] - values[0] * raw_std ** 2) <= MEAN_ATOL
                scaling_ok &= abs(values[3] - values[1] * raw_std) <= MEAN_ATOL
            for column, value in enumerate(values):
                adjusted = value - item["corrections"][column]
                updated = item["sums"][column] + adjusted
                item["corrections"][column] = (updated - item["sums"][column]) - adjusted
                item["sums"][column] = updated
    label = str(path.relative_to(audit.run_dir))
    audit.check(not unexpected, label + " only expected method rows", sorted(unexpected))
    audit.check(order_ok, label + " every sample ID agrees in source order")
    audit.check(numeric_ok, label + " all errors finite and nonnegative")
    audit.check(scaling_ok, label + " raw/standardized per-origin scaling")
    maximum = 0.0
    for key, target_means in expected.items():
        item = state[key]
        audit.check(item["count"] == len(identifiers), label + " row count " + "/".join(key))
        if item["count"]:
            means = np.array(item["sums"]) / item["count"]
            discrepancy = audit.close(means, target_means, label + " recomputed means " + "/".join(key))
            maximum = max(maximum, discrepancy)
    return {"rows_read": rows, "expected_rows": len(expected) * len(identifiers),
            "series": len(expected), "max_absolute_mean_discrepancy": maximum if math.isfinite(maximum) else None}


def audit_group(audit: Audit, dataset: str, dimension: int, seed: int, config: dict, arrays: dict) -> dict:
    group = audit.run_dir / dataset / f"d{dimension}" / f"seed{seed}"
    label = str(group.relative_to(audit.run_dir))
    names = config["architectures"]
    pairs = {f"{source}__to__{target}": (source, target) for source in names for target in names if source != target}
    evaluation = read_json(group / "evaluation.json")
    audit.check(finite_tree(evaluation), label + " finite evaluation values")
    audit.check(set(evaluation["model_names"]) == set(names), label + " architecture inventory")
    audit.check(set(evaluation["pairwise"]) == set(pairs), label + " six directed pair inventory")
    audit.check(evaluation["input_shape"] == list(arrays["x_test"].shape[1:]), label + " input shape")
    for artifact in set(evaluation["artifacts"].values()) | {"training_summary.json"}:
        audit.hashed(group / artifact)
    counts = {split: len(arrays[f"x_{split}"]) for split in SPLITS}
    audit.check(evaluation["counts"] == counts, label + " full split counts")
    encoder_counts = {}
    heads = 0
    for name in names:
        directory = group / name
        model_config = read_json(directory / "model_config.json")
        audit.hashed(directory / "model_config.json")
        audit.check((model_config["dataset"], model_config["architecture"], model_config["latent_dim"]) == (dataset, name, dimension), label + "/" + name + " model identity")
        encoder_counts[name] = model_config["parameters"]["encoder"]
        audit_training(audit, directory, config, arrays, seed)
        if dataset == "etth1":
            audit_training(audit, directory / "forecast_head", config, arrays, seed, head=True)
            heads += 1
    audit.check(min(encoder_counts.values()) > 0 and max(encoder_counts.values()) / min(encoder_counts.values()) <= 1.10,
                label + " encoder budgets within 10 percent", encoder_counts)
    with np.load(group / "codes.npz", allow_pickle=False) as loaded:
        codes = {key: loaded[key] for key in loaded.files}
    for split in SPLITS:
        audit.check(np.array_equal(codes[f"ids_{split}"], arrays[f"ids_{split}"].astype(str)), label + f" {split} code IDs")
        if f"labels_{split}" in arrays:
            audit.check(np.array_equal(codes[f"labels_{split}"], arrays[f"labels_{split}"]), label + f" {split} labels")
        for name in names:
            value = codes[f"{name}_{split}"]
            audit.check(value.shape == (counts[split], dimension) and np.isfinite(value).all(), label + f" {name}/{split} code matrix")
    expected_rows = {}
    for name in names:
        native = evaluation["reconstruction"][name]
        expected_rows[(name, name, "native")] = [native["mse"]["mean"], native["mae"]["mean"], 0.0]
        diagnostic = evaluation["noncollapse"][name]
        audit.check(diagnostic["n_samples"] == counts["test"] and diagnostic["latent_dimension"] == dimension, label + "/" + name + " diagnostics dimensions")
        audit.check(len(diagnostic["variance"]) == dimension and len(diagnostic["covariance_eigenvalues"]) == dimension, label + "/" + name + " diagnostics shapes")
        audit.check(0 <= diagnostic["numerical_rank"] <= dimension and 0 <= diagnostic["effective_rank"] <= dimension + 1e-9, label + "/" + name + " rank bounds")
    map_expected = {f"{pair}__{method}__{field}" for pair in pairs for method in METHODS for field in ("matrix", "bias", "source_mean", "target_mean")}
    with np.load(group / "alignment_maps.npz", allow_pickle=False) as maps:
        audit.check(set(maps.files) == map_expected, label + " complete map archive")
        for pair, (source, target) in pairs.items():
            item = evaluation["pairwise"][pair]
            audit.check((item["source"], item["target"]) == (source, target), label + "/" + pair + " direction")
            audit.check(set(item["methods"]) == set(METHODS), label + "/" + pair + " five methods")
            cka = item["linear_cka"]
            audit.check(cka is None or 0 <= cka <= 1, label + "/" + pair + " CKA range")
            source_mean = codes[source + "_train"].mean(axis=0, dtype=np.float64)
            target_mean = codes[target + "_train"].mean(axis=0, dtype=np.float64)
            for method in METHODS:
                prefix = pair + "__" + method
                fields = {field: maps[prefix + "__" + field] for field in ("matrix", "bias", "source_mean", "target_mean")}
                for field, value in fields.items():
                    shape = (dimension, dimension) if field == "matrix" else (dimension,)
                    audit.check(value.shape == shape and np.isfinite(value).all(), label + "/" + prefix + "/" + field)
                matrix, bias = fields["matrix"], fields["bias"]
                audit.close(fields["source_mean"], source_mean, label + "/" + prefix + " training source center", atol=1e-10)
                audit.close(fields["target_mean"], target_mean, label + "/" + prefix + " training target center", atol=1e-10)
                if method == "identity":
                    audit.close(matrix, np.eye(dimension), label + "/" + prefix + " identity matrix", atol=0)
                    audit.close(bias, np.zeros(dimension), label + "/" + prefix + " zero bias", atol=0)
                else:
                    audit.close(bias, target_mean - source_mean @ matrix, label + "/" + prefix + " centered intercept", atol=1e-10)
                if method == "constant_code":
                    audit.close(matrix, np.zeros((dimension, dimension)), label + "/" + prefix + " constant matrix", atol=0)
                if method == "procrustes":
                    audit.close(matrix.T @ matrix, np.eye(dimension), label + "/" + prefix + " orthogonality", atol=1e-10)
                metrics = item["methods"][method]
                if method in ("affine", "shuffled_affine"):
                    audit.check(metrics["ridge_lambda"] in RIDGE_GRID, label + "/" + prefix + " selected lambda")
                    val_difference = codes[source + "_val"] @ matrix + bias - codes[target + "_val"]
                    audit.close(np.mean(val_difference ** 2), metrics["validation_coordinate_mse"], label + "/" + prefix + " validation coordinate MSE")
                difference = codes[source + "_test"] @ matrix + bias - codes[target + "_test"]
                audit.close(np.mean(difference ** 2), metrics["coordinate_mse"]["mean"], label + "/" + prefix + " independent test coordinate MSE")
                expected_rows[(source, target, method)] = [metrics["cross_reconstruction_mse"]["mean"], metrics["cross_reconstruction_mae"]["mean"], metrics["coordinate_mse"]["mean"]]
    report = {"models": len(names), "forecast_heads": heads, "encoder_parameters": encoder_counts,
              "reconstruction": stream_errors(audit, group / "reconstruction_per_sample.csv.gz", expected_rows, arrays["ids_test"], ("mse", "mae", "coordinate_mse"))}
    with np.load(group / "examples.npz", allow_pickle=False) as examples:
        audit.check(np.array_equal(examples["input"], arrays["x_test"][:16]), label + " example inputs")
        audit.check(np.array_equal(examples["ids"], arrays["ids_test"][:16].astype(str)), label + " example IDs")
        for name in names:
            value = examples["native_" + name]
            audit.check(value.shape == arrays["x_test"][:16].shape and np.isfinite(value).all(), label + "/" + name + " finite example reconstructions")
    if dataset == "etth1":
        report["forecast"] = audit_forecasts(audit, group, evaluation["forecast"], arrays, names, pairs, dimension)
    return report


def audit_forecasts(audit: Audit, group: Path, forecast: dict, arrays: dict, names: list, pairs: dict, dimension: int) -> dict:
    label = str(group.relative_to(audit.run_dir))
    ids = arrays["forecast_ids_test"]
    horizon = arrays["forecast_y_test"].shape[1]
    std = float(arrays["ot_std"])
    audit.close(forecast["ot_mean"], arrays["ot_mean"], label + " forecast OT mean", atol=1e-12)
    audit.close(forecast["ot_std"], std, label + " forecast OT std", atol=1e-12)
    audit.check(set(forecast["native"]) == set(names) and set(forecast["transfer"]) == set(pairs), label + " forecast native/transfer inventory")
    audit.check(set(forecast["baselines"]) == {"persistence", "daily_seasonal", "training_mean"}, label + " forecast baseline inventory")
    with np.load(group / "forecast_codes.npz", allow_pickle=False) as codes:
        audit.check(set(codes.files) == {"ids", *names}, label + " forecast code archive inventory")
        audit.check(np.array_equal(codes["ids"], ids.astype(str)), label + " forecast code IDs")
        for name in names:
            value = codes[name]
            audit.check(value.shape == (len(ids), dimension) and np.isfinite(value).all(), label + "/" + name + " forecast code shape/finite")
    metrics = {(name, name, "native"): forecast["native"][name] for name in names}
    for pair, (source, target) in pairs.items():
        audit.check(set(forecast["transfer"][pair]) == set(METHODS), label + "/" + pair + " forecast five methods")
        for method in METHODS:
            metrics[(source, target, method)] = forecast["transfer"][pair][method]
    metrics.update({("baseline", "OT", name): value for name, value in forecast["baselines"].items()})
    expected = {}
    for key, value in metrics.items():
        suffix = "/".join(key)
        audit.check(value["n_origins"] == len(ids) and value["horizon"] == horizon, label + "/" + suffix + " all forecast origins and leads")
        standard, raw = value["standardized"], value["raw"]
        expected[key] = [standard["mse"], standard["mae"], raw["mse"], raw["mae"]]
        audit.close(raw["mse"], standard["mse"] * std ** 2, label + "/" + suffix + " MSE units")
        audit.close(raw["mae"], standard["mae"] * std, label + "/" + suffix + " MAE units")
        for unit, measured in (("standardized", standard), ("raw", raw)):
            audit.close(measured["rmse"], math.sqrt(measured["mse"]), label + "/" + suffix + "/" + unit + " RMSE")
        leads = np.asarray(value["per_lead_mae_standardized"])
        raw_leads = np.asarray(value["per_lead_mae_raw"])
        audit.check(leads.shape == raw_leads.shape == (horizon,) and np.isfinite(leads).all() and np.isfinite(raw_leads).all(), label + "/" + suffix + " lead MAE shapes")
        audit.close(raw_leads, leads * std, label + "/" + suffix + " lead MAE units")
        audit.close(leads.mean(), standard["mae"], label + "/" + suffix + " mean over lead MAEs")
    return stream_errors(audit, group / "forecast_per_origin.csv.gz", expected, ids,
                         ("mse_standardized", "mae_standardized", "mse_raw", "mae_raw"), raw_std=std)


def validate_run(run_dir: Path = DEFAULT_RUN) -> dict:
    audit = Audit(run_dir)
    config = audit.stage("Read run configuration", read_json, audit.run_dir / "config.json")
    progress = audit.stage("Read run progress", read_json, audit.run_dir / "progress.json")
    if config is None or progress is None:
        return audit.finish(incomplete=True)
    expected_groups = len(config["datasets"]) * len(config["latent_dimensions"]) * len(config["seeds"])
    expected_models = expected_groups * len(config["architectures"])
    expected_heads = len(config["latent_dimensions"]) * len(config["seeds"]) * len(config["architectures"]) if "etth1" in config["datasets"] else 0
    audit.result["expected"] = {"groups": expected_groups, "autoencoders": expected_models, "forecast_heads": expected_heads}
    audit.result["reported_progress"] = progress
    complete = progress.get("status") == "completed" and progress.get("completed_models") == expected_models and progress.get("completed_groups") == expected_groups
    audit.check(complete, "Run reports all configured training and evaluations completed")
    if not complete:
        audit.result["coverage"]["group_sampling"] = "No artifact audit performed: run is incomplete"
        return audit.finish(incomplete=True)
    provenance = audit.stage("Source provenance audit", audit_provenance, audit, config)
    manifest = audit.stage("Read data manifest", read_json, audit.run_dir / "data_manifest.json")
    audit.stage("Hash data manifest", audit.hashed, audit.run_dir / "data_manifest.json")
    observed = {"groups": 0, "autoencoders": 0, "forecast_heads": 0}
    if provenance is not None and manifest is not None:
        data_root = Path(manifest["root"])
        for dataset in config["datasets"]:
            print(f"Auditing data: {dataset}", flush=True)
            arrays = audit.stage(dataset + " data audit", audit_data, audit, dataset, manifest, data_root, provenance)
            if arrays is None:
                continue
            for dimension in config["latent_dimensions"]:
                for seed in config["seeds"]:
                    label = f"{dataset}/d{dimension}/seed{seed}"
                    print(f"Auditing group: {label}", flush=True)
                    report = audit.stage(label, audit_group, audit, dataset, dimension, seed, config, arrays)
                    if report is not None:
                        audit.result["groups"][label] = report
                        observed["groups"] += 1
                        observed["autoencoders"] += report["models"]
                        observed["forecast_heads"] += report["forecast_heads"]
            del arrays
    audit.result["observed"] = observed
    audit.check(observed == audit.result["expected"], "All configured groups/models/heads audited", observed)
    audit.result["coverage"]["reconstruction_rows_read"] = sum(group["reconstruction"]["rows_read"] for group in audit.result["groups"].values())
    audit.result["coverage"]["forecast_rows_read"] = sum(group.get("forecast", {}).get("rows_read", 0) for group in audit.result["groups"].values())
    audit.result["coverage"]["hashed_files"] = len(audit.result["hashes"])
    checkpoint_paths = [Path(path) for path in audit.result["hashes"] if Path(path).name == "best.pt"]
    audit.result["coverage"]["best_autoencoder_checkpoints_hashed"] = sum(path.parent.name != "forecast_head" for path in checkpoint_paths)
    audit.result["coverage"]["best_forecast_head_checkpoints_hashed"] = sum(path.parent.name == "forecast_head" for path in checkpoint_paths)
    for kind, count in (("autoencoder", expected_models), ("forecast_head", expected_heads)):
        audit.check(audit.result["coverage"][f"best_{kind}_checkpoints_hashed"] == count, f"All {kind} best checkpoint hashes verified")
    for kind in ("reconstruction", "forecast"):
        discrepancies = [group[kind]["max_absolute_mean_discrepancy"] for group in audit.result["groups"].values() if kind in group]
        audit.result["coverage"][f"max_{kind}_mean_discrepancy"] = max(discrepancies, default=None) if all(value is not None for value in discrepancies) else None
    return audit.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    result = validate_run(args.run_dir)
    print(json.dumps({key: result[key] for key in ("status", "checks_passed", "checks_failed", "elapsed_seconds")}, indent=2))
    for error in result["errors"][:20]:
        print(json.dumps(error))
    return {"passed": 0, "failed": 1, "incomplete": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
