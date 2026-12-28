"""Frozen reconstruction/alignment evaluation; no test-set fitting or tuning.

Row-vector convention: ``target_code = source_code @ matrix + bias``.
Only training pairs determine centers and fitted map coefficients. Validation
coordinate MSE selects the affine ridge penalty. Test examples are used once
for the reported measurements. Raw forecasting values are OT data units; this
module does not assign them a temperature or other physical unit.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


RIDGE_GRID = (1e-6, 1e-3, 0.1, 1.0)


def _matrix(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or not result.shape[0] or not result.shape[1]:
        raise ValueError("Expected a nonempty sample-by-feature matrix")
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite features are not valid alignment inputs")
    return result


@dataclass
class AffineMap:
    matrix: np.ndarray
    bias: np.ndarray
    source_mean: np.ndarray
    target_mean: np.ndarray
    ridge_lambda: float | None = None
    validation_coordinate_mse: float | None = None
    shuffle_seed: int | None = None

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values) @ self.matrix + self.bias


def fit_orthogonal_procrustes(x: np.ndarray, y: np.ndarray) -> AffineMap:
    """Fit a centered rigid map, using training means and no fitted scale."""
    x, y = _matrix(x), _matrix(y)
    if x.shape != y.shape:
        raise ValueError("Orthogonal Procrustes requires paired equal dimensions")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    u, _, vt = np.linalg.svd((x - mx).T @ (y - my), full_matrices=False)
    rotation = u @ vt
    return AffineMap(rotation, my - mx @ rotation, mx, my)


def fit_affine_ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> AffineMap:
    """Fit ||Xc W-Yc||_F^2/n + ridge*||W||_F^2; intercept unpenalized."""
    x, y = _matrix(x), _matrix(y)
    if x.shape[0] != y.shape[0] or ridge < 0:
        raise ValueError("Need paired rows and a nonnegative ridge penalty")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    if ridge == 0:
        coefficient = np.linalg.lstsq(xc, yc, rcond=None)[0]
    else:
        coefficient = np.linalg.solve(
            xc.T @ xc / len(x) + ridge * np.eye(x.shape[1]),
            xc.T @ yc / len(x),
        )
    return AffineMap(coefficient, my - mx @ coefficient, mx, my, float(ridge))


def select_affine_ridge(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    penalties: tuple[float, ...] = RIDGE_GRID,
) -> AffineMap:
    """Select coefficients already fitted on train; never refit on validation."""
    if not penalties:
        raise ValueError("At least one ridge penalty is required")
    val_x, val_y = _matrix(val_x), _matrix(val_y)
    best = None
    for penalty in penalties:
        candidate = fit_affine_ridge(train_x, train_y, penalty)
        candidate.validation_coordinate_mse = float(
            np.mean((candidate.transform(val_x) - val_y) ** 2)
        )
        if best is None or candidate.validation_coordinate_mse < best.validation_coordinate_mse:
            best = candidate
    assert best is not None
    return best


def linear_cka(x: np.ndarray, y: np.ndarray) -> float | None:
    """Biased linear CKA, centered on the evaluated paired sample collection.

    Centering here defines a descriptive test statistic, not a fitted map.
    A constant representation gives an undefined denominator and returns None.
    """
    x, y = _matrix(x), _matrix(y)
    if len(x) != len(y):
        raise ValueError("CKA requires paired sample rows")
    if np.all(x == x[:1]) or np.all(y == y[:1]):
        return None
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    # Rescale first to avoid unnecessary under/overflow. CKA is scale invariant.
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0 or ny == 0:
        return None
    x, y = x / nx, y / ny
    denominator = np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")
    if denominator == 0:
        return None
    return float(np.clip(np.linalg.norm(x.T @ y, "fro") ** 2 / denominator, 0, 1))


def representation_diagnostics(values: np.ndarray) -> dict[str, Any]:
    x = _matrix(values)
    xc = x - x.mean(axis=0)
    covariance = xc.T @ xc / max(len(x) - 1, 1)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    total = eigenvalues.sum()
    probabilities = eigenvalues[eigenvalues > 0] / total if total > 0 else np.array([])
    effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities)))) if total > 0 else 0.0
    threshold = float(eigenvalues.max(initial=0) * max(x.shape) * np.finfo(np.float64).eps)
    return {
        "n_samples": len(x),
        "latent_dimension": x.shape[1],
        "variance": np.diag(covariance).tolist(),
        "covariance_eigenvalues": eigenvalues.tolist(),
        "effective_rank": effective_rank,
        "numerical_rank": int(np.count_nonzero(eigenvalues > threshold)),
        "numerical_rank_threshold": threshold,
        "total_variance": float(total),
        "convention": "sample covariance, entropy effective rank; coordinate dependent",
    }


def _statistics(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def _ids(data: dict, split: str, n: int, forecast: bool = False) -> np.ndarray:
    key = f"forecast_ids_{split}" if forecast else f"ids_{split}"
    values = np.asarray(data.get(key, [f"{split}_{i:07d}" for i in range(n)]))
    if len(values) != n:
        raise ValueError(f"{key} and inputs have different lengths")
    # Unicode makes archives readable with allow_pickle=False.
    return values.astype(str)


def _as_tensor(values: np.ndarray, device: str) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=device)


@torch.inference_mode()
def _encode(model: torch.nn.Module, inputs: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    pieces = []
    for start in range(0, len(inputs), batch_size):
        code = model.encode(_as_tensor(inputs[start:start + batch_size], device))
        if not isinstance(code, torch.Tensor) or code.ndim != 2:
            raise ValueError("model.encode must return a [batch, latent_dimension] tensor")
        pieces.append(code.detach().float().cpu().numpy())
    if not pieces:
        raise ValueError("Cannot evaluate an empty split")
    result = np.concatenate(pieces)
    if not np.isfinite(result).all():
        raise ValueError("Encoder returned nonfinite values")
    return result


@torch.inference_mode()
def _decode_errors(
    model: torch.nn.Module,
    codes: np.ndarray,
    inputs: np.ndarray,
    device: str,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mse, mae, examples = [], [], []
    for start in range(0, len(codes), batch_size):
        reconstructed = model.decode(_as_tensor(codes[start:start + batch_size], device))
        target = _as_tensor(inputs[start:start + batch_size], device)
        if reconstructed.shape != target.shape:
            raise ValueError(f"Decoder shape {reconstructed.shape} differs from target {target.shape}")
        difference = (reconstructed.float() - target).flatten(start_dim=1)
        mse.append(difference.square().mean(dim=1).cpu().numpy())
        mae.append(difference.abs().mean(dim=1).cpu().numpy())
        if start < 16:
            examples.append(reconstructed[:16 - start].float().cpu().numpy())
    mse, mae = np.concatenate(mse), np.concatenate(mae)
    if not np.isfinite(mse).all() or not np.isfinite(mae).all():
        raise ValueError("Nonfinite reconstruction errors")
    return mse, mae, np.concatenate(examples)


@torch.inference_mode()
def _head_predict(head: torch.nn.Module, codes: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    pieces = []
    for start in range(0, len(codes), batch_size):
        value = head(_as_tensor(codes[start:start + batch_size], device))
        if value.ndim == 3 and value.shape[-1] == 1:
            value = value[..., 0]
        if value.ndim != 2:
            raise ValueError("Forecast heads must return [batch, horizon]")
        pieces.append(value.float().cpu().numpy())
    return np.concatenate(pieces)


def _forecast_metrics(prediction: np.ndarray, target: np.ndarray, ot_std: float) -> tuple[dict, np.ndarray, np.ndarray]:
    if prediction.shape != target.shape:
        raise ValueError(f"Forecast shape {prediction.shape} differs from target {target.shape}")
    difference = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    if not np.isfinite(difference).all():
        raise ValueError("Nonfinite forecast errors")
    per_origin_mse = np.mean(difference ** 2, axis=1)
    per_origin_mae = np.mean(np.abs(difference), axis=1)
    mean_mse, mean_mae = float(per_origin_mse.mean()), float(per_origin_mae.mean())
    metrics = {
        "n_origins": len(target),
        "horizon": target.shape[1],
        "standardized": {"mse": mean_mse, "mae": mean_mae, "rmse": float(np.sqrt(mean_mse))},
        "raw": {"mse": mean_mse * ot_std ** 2, "mae": mean_mae * ot_std, "rmse": float(np.sqrt(mean_mse)) * ot_std},
        "per_lead_mae_standardized": np.abs(difference).mean(axis=0).tolist(),
        "per_lead_mae_raw": (np.abs(difference).mean(axis=0) * ot_std).tolist(),
    }
    return metrics, per_origin_mse, per_origin_mae


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_group(
    group_dir: Path,
    models: dict[str, torch.nn.Module],
    data: dict[str, Any],
    device: str,
    batch_size: int = 512,
    *,
    forecast_heads: dict[str, torch.nn.Module] | None = None,
) -> dict[str, Any]:
    """Evaluate a dataset/dimension/seed group after all models are trained.

    Required data: x_train/x_val/x_test and optional ids_train/ids_val/ids_test.
    ETT forecasting additionally uses forecast_x_test, forecast_y_test,
    forecast_ids_test, ot_mean/ot_std. The training-mean baseline is fitted from
    x_train's OT channel (last channel by default, override ot_index). Labels
    are copied into the code archive but never used to fit maps.
    """
    if batch_size <= 0 or len(models) < 2:
        raise ValueError("Need a positive batch size and at least two models")
    group_dir = Path(group_dir)
    group_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(models)
    counts = {split: len(data[f"x_{split}"]) for split in ("train", "val", "test")}
    if any(n == 0 for n in counts.values()):
        raise ValueError("Train, validation, and test must all be nonempty")
    codes: dict[str, dict[str, np.ndarray]] = {}
    archive: dict[str, np.ndarray] = {}
    for split, count in counts.items():
        archive[f"ids_{split}"] = _ids(data, split, count)
        if f"labels_{split}" in data:
            archive[f"labels_{split}"] = np.asarray(data[f"labels_{split}"])
    for name, model in models.items():
        model.to(device).eval()
        codes[name] = {}
        for split in counts:
            codes[name][split] = _encode(model, data[f"x_{split}"], device, batch_size)
            archive[f"{name}_{split}"] = codes[name][split]
    np.savez_compressed(group_dir / "codes.npz", **archive)

    result: dict[str, Any] = {
        "schema_version": 1,
        "model_names": names,
        "counts": counts,
        "input_shape": list(np.asarray(data["x_test"]).shape[1:]),
        "fit_policy": {
            "map_coefficients_and_centers": "training pairs only; encoders frozen",
            "affine_ridge_selection": "validation coordinate MSE; no train+validation refit",
            "ridge_grid": list(RIDGE_GRID),
            "ridge_convention": "||Xc W-Yc||_F^2/n + lambda*||W||_F^2; unpenalized intercept",
            "shuffled_control": "shuffle training target rows; same true validation criterion",
            "test_usage": "evaluation only; CKA centers its evaluated sample collection",
            "reconstruction_units": "input units after declared dataset preprocessing",
        },
        "reconstruction": {},
        "noncollapse": {},
        "pairwise": {},
        "artifacts": {
            "codes": "codes.npz", "maps": "alignment_maps.npz",
            "reconstruction_per_sample": "reconstruction_per_sample.csv.gz",
            "examples": "examples.npz", "evaluation": "evaluation.json",
        },
    }
    test_inputs = data["x_test"]
    test_ids = archive["ids_test"]
    examples: dict[str, np.ndarray] = {
        "input": np.asarray(test_inputs[:16]), "ids": test_ids[:16],
    }
    maps: dict[str, dict[str, AffineMap]] = {}
    map_archive: dict[str, np.ndarray] = {}
    with gzip.open(group_dir / "reconstruction_per_sample.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "source", "target", "method", "mse", "mae", "coordinate_mse"])
        for name in names:
            mse, mae, sample_recon = _decode_errors(models[name], codes[name]["test"], test_inputs, device, batch_size)
            result["reconstruction"][name] = {"mse": _statistics(mse), "mae": _statistics(mae)}
            result["noncollapse"][name] = representation_diagnostics(codes[name]["test"])
            examples[f"native_{name}"] = sample_recon
            writer.writerows((sid, name, name, "native", float(a), float(b), 0.0)
                             for sid, a, b in zip(test_ids, mse, mae))
        for source in names:
            for target in names:
                if source == target:
                    continue
                pair = f"{source}__to__{target}"
                sx, ty = codes[source], codes[target]
                dimension = sx["train"].shape[1]
                if ty["train"].shape[1] != dimension:
                    raise ValueError("A group must have one common latent dimension")
                mx, my = sx["train"].mean(axis=0, dtype=np.float64), ty["train"].mean(axis=0, dtype=np.float64)
                shuffle_seed = int.from_bytes(hashlib.sha256(pair.encode()).digest()[:4], "little")
                permutation = np.random.default_rng(shuffle_seed).permutation(counts["train"])
                pair_maps = {
                    "identity": AffineMap(np.eye(dimension), np.zeros(dimension), mx, my),
                    "procrustes": fit_orthogonal_procrustes(sx["train"], ty["train"]),
                    "affine": select_affine_ridge(sx["train"], ty["train"], sx["val"], ty["val"]),
                    "shuffled_affine": select_affine_ridge(sx["train"], ty["train"][permutation], sx["val"], ty["val"]),
                    "constant_code": AffineMap(np.zeros((dimension, dimension)), my, mx, my),
                }
                pair_maps["shuffled_affine"].shuffle_seed = shuffle_seed
                maps[pair] = pair_maps
                pair_result = {"source": source, "target": target,
                               "linear_cka": linear_cka(sx["test"], ty["test"]), "methods": {}}
                for method, mapping in pair_maps.items():
                    mapped = mapping.transform(sx["test"])
                    code_mse = np.mean((mapped - ty["test"]) ** 2, axis=1)
                    mse, mae, sample_recon = _decode_errors(models[target], mapped, test_inputs, device, batch_size)
                    pair_result["methods"][method] = {
                        "coordinate_mse": _statistics(code_mse),
                        "cross_reconstruction_mse": _statistics(mse),
                        "cross_reconstruction_mae": _statistics(mae),
                        "ridge_lambda": mapping.ridge_lambda,
                        "validation_coordinate_mse": mapping.validation_coordinate_mse,
                        "shuffle_seed": mapping.shuffle_seed,
                    }
                    prefix = f"{pair}__{method}"
                    for key in ("matrix", "bias", "source_mean", "target_mean"):
                        map_archive[f"{prefix}__{key}"] = getattr(mapping, key)
                    examples[prefix] = sample_recon
                    writer.writerows((sid, source, target, method, float(a), float(b), float(c))
                                     for sid, a, b, c in zip(test_ids, mse, mae, code_mse))
                result["pairwise"][pair] = pair_result
    np.savez_compressed(group_dir / "alignment_maps.npz", **map_archive)

    if forecast_heads is not None:
        if set(forecast_heads) != set(models):
            raise ValueError("Forecast heads must be supplied for every model")
        for head in forecast_heads.values():
            head.to(device).eval()
        future_inputs = np.asarray(data["forecast_x_test"])
        future_target = np.asarray(data["forecast_y_test"])
        if future_target.ndim == 3 and future_target.shape[-1] == 1:
            future_target = future_target[..., 0]
        if future_target.ndim != 2 or len(future_target) != len(future_inputs):
            raise ValueError("Forecast targets must be [origins, horizon]")
        future_ids = _ids(data, "test", len(future_inputs), forecast=True)
        ot_mean, ot_std = float(np.asarray(data["ot_mean"]).item()), float(np.asarray(data["ot_std"]).item())
        if not np.isfinite(ot_mean) or not np.isfinite(ot_std) or ot_std <= 0:
            raise ValueError("OT training mean/std must be finite and std positive")
        ot_index = int(data.get("ot_index", -1))
        future_codes = {name: _encode(models[name], future_inputs, device, batch_size) for name in names}
        np.savez_compressed(group_dir / "forecast_codes.npz", ids=future_ids, **future_codes)
        result["artifacts"].update({"forecast_codes": "forecast_codes.npz", "forecast_per_origin": "forecast_per_origin.csv.gz"})
        result["forecast"] = {"native": {}, "transfer": {}, "baselines": {},
                              "ot_mean": ot_mean, "ot_std": ot_std,
                              "raw_units": "original OT data units (no physical unit assumed)"}
        examples["forecast_input"] = future_inputs[:16]
        examples["forecast_target"] = future_target[:16]
        examples["forecast_ids"] = future_ids[:16]
        examples["ot_mean"] = np.array(ot_mean)
        examples["ot_std"] = np.array(ot_std)
        with gzip.open(group_dir / "forecast_per_origin.csv.gz", "wt", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "source", "target", "method", "mse_standardized", "mae_standardized", "mse_raw", "mae_raw"])

            def record(prediction: np.ndarray, source: str, target: str, method: str) -> dict:
                measured, per_mse, per_mae = _forecast_metrics(prediction, future_target, ot_std)
                writer.writerows((sid, source, target, method, float(a), float(b),
                                  float(a * ot_std ** 2), float(b * ot_std))
                                 for sid, a, b in zip(future_ids, per_mse, per_mae))
                examples[f"forecast_{source}__{target}__{method}"] = prediction[:16]
                return measured

            for name in names:
                prediction = _head_predict(forecast_heads[name], future_codes[name], device, batch_size)
                result["forecast"]["native"][name] = record(prediction, name, name, "native")
            for pair, pair_maps in maps.items():
                source, target = pair.split("__to__")
                result["forecast"]["transfer"][pair] = {}
                for method, mapping in pair_maps.items():
                    prediction = _head_predict(forecast_heads[target], mapping.transform(future_codes[source]), device, batch_size)
                    result["forecast"]["transfer"][pair][method] = record(prediction, source, target, method)
            history = future_inputs[..., ot_index]
            if history.ndim != 2 or history.shape[1] < 24:
                raise ValueError("ETTh1 baselines require [origins, >=24 hourly steps, channels]")
            horizon = future_target.shape[1]
            # ETTh1 is hourly. This deliberately differs from the earlier 15-min UCI protocol.
            seasonal = history[:, -24:][:, np.arange(horizon) % 24]
            if "ot_train_mean_standardized" in data:
                train_mean = float(data["ot_train_mean_standardized"])
                mean_source = "provided training-only OT mean in standardized units"
            else:
                train_mean = float(np.mean(np.asarray(data["x_train"])[..., ot_index], dtype=np.float64))
                mean_source = "training reconstruction windows only (overlap-weighted OT mean)"
            result["forecast"]["training_mean_baseline_fit"] = mean_source
            baseline_predictions = {
                "persistence": np.repeat(history[:, -1:], horizon, axis=1),
                "daily_seasonal": seasonal,
                "training_mean": np.full_like(future_target, train_mean),
            }
            for name, prediction in baseline_predictions.items():
                result["forecast"]["baselines"][name] = record(prediction, "baseline", "OT", name)
    np.savez_compressed(group_dir / "examples.npz", **examples)
    _save_json(group_dir / "evaluation.json", result)
    return result
