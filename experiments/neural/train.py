"""Train the declared three-encoder AE comparison; resume from local checkpoints.

Run from any directory: python train.py
Only the public benchmark data loader downloads files. No external compute is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
from torch import nn

from data import load_dataset, prepare
from models import build_model, build_forecast_head, parameter_counts

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_replace(temporary, target):
    # Indexers and sync clients can briefly hold a Windows file without delete sharing.
    # Retry only the file replacement; numerical training state is unaffected.
    for attempt in range(50):
        try:
            Path(temporary).replace(target)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.1)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    atomic_replace(temporary, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_checkpoint(path, value):
    temporary = Path(path).with_suffix(".tmp.pt")
    torch.save(value, temporary)
    atomic_replace(temporary, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def batches(tensor, size):
    for start in range(0, len(tensor), size):
        yield tensor[start:start + size]


@torch.no_grad()
def validation_loss(model, x, batch_size, target=None, metric="mse"):
    model.eval()
    total = torch.zeros((), device=x.device, dtype=torch.float64)
    for start in range(0, len(x), batch_size):
        xx = x[start:start + batch_size]
        yy = xx if target is None else target[start:start + batch_size]
        error = model(xx) - yy
        loss = error.square().mean() if metric == "mse" else error.abs().mean()
        total += loss.double() * len(xx)
    value = float((total / len(x)).cpu())
    if not np.isfinite(value):
        raise RuntimeError("Non-finite validation loss")
    return value


def fit(module, train_x, val_x, out_dir, config, *, train_y=None, val_y=None,
        seed, epochs, patience=None, selection_metric="mse", progress=None):
    """MSE optimization, training-only updates, validation-only checkpoint choice."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = train_x.device
    metadata_path = out_dir / "training.json"
    best_path = out_dir / "best.pt"
    if metadata_path.exists():
        finished = json.loads(metadata_path.read_text(encoding="utf-8"))
        if finished.get("status") == "completed":
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
            module.load_state_dict(checkpoint["state_dict"])
            return finished
    generator = torch.Generator(device=device).manual_seed(seed + 100000)
    optimizer = torch.optim.Adam(module.parameters(), lr=config["learning_rate"])
    latest = out_dir / "latest.pt"
    best_value = float("inf")
    history, best_epoch, start_epoch, stale, elapsed_before = [], 0, 0, 0, 0.0
    if latest.exists():
        checkpoint = torch.load(latest, map_location=device, weights_only=True)
        module.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["shuffle_rng"].cpu())
        torch.set_rng_state(checkpoint["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint["cuda_rng"]])
        history, best_value = checkpoint["history"], checkpoint["best_value"]
        best_epoch, start_epoch = checkpoint["best_epoch"], checkpoint["epoch"]
        stale, elapsed_before = checkpoint["stale"], checkpoint["elapsed_seconds"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    batch_size = config["batch_size"]
    for epoch in range(start_epoch + 1, epochs + 1):
        if patience is not None and stale >= patience:
            break
        epoch_started = time.perf_counter()
        module.train()
        order = torch.randperm(len(train_x), generator=generator, device=device)
        total = torch.zeros((), device=device, dtype=torch.float64)
        for indices in batches(order, batch_size):
            xx = train_x[indices]
            yy = xx if train_y is None else train_y[indices]
            optimizer.zero_grad(set_to_none=True)
            pred = module(xx)
            loss = nn.functional.mse_loss(pred, yy)
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), config["gradient_clip_norm"])
            optimizer.step()
            total += loss.detach().double() * len(xx)
        training_value = float((total / len(train_x)).cpu())
        if not np.isfinite(training_value):
            raise RuntimeError(f"Non-finite training loss at {out_dir}, epoch {epoch}")
        val = validation_loss(module, val_x, batch_size, val_y, selection_metric)
        improved = val < best_value
        if improved:
            best_value, best_epoch, stale = val, epoch, 0
            save_checkpoint(best_path, {"state_dict": cpu_state(module), "epoch": epoch,
                "validation_value": val, "selection_metric": selection_metric})
        else:
            stale += 1
        record = {"epoch": epoch, "train_mse": training_value,
                  "validation_" + selection_metric: val,
                  "epoch_seconds": time.perf_counter() - epoch_started}
        history.append(record)
        elapsed = elapsed_before + time.perf_counter() - started
        save_checkpoint(latest, {"state_dict": module.state_dict(),
            "optimizer": optimizer.state_dict(), "shuffle_rng": generator.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "history": history, "best_value": best_value, "best_epoch": best_epoch,
            "epoch": epoch, "stale": stale, "elapsed_seconds": elapsed})
        write_json(out_dir / "history.json", history)
        if progress:
            progress.update(phase="training", epoch=epoch, max_epochs=epochs,
                            train_mse=training_value, validation_value=val,
                            model_directory=str(out_dir), updated_utc=now())
            write_json(Path(progress["run_directory"]) / "progress.json", progress)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"{out_dir.name} epoch {epoch}/{epochs} train={training_value:.6g} "
                  f"val_{selection_metric}={val:.6g} seconds={record['epoch_seconds']:.2f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = elapsed_before + time.perf_counter() - started
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    module.load_state_dict(checkpoint["state_dict"])
    result = {"status": "completed", "best_epoch": best_epoch,
        "best_validation_value": best_value, "selection_metric": selection_metric,
        "epochs_executed": len(history), "max_epochs": epochs, "patience": patience,
        "optimizer_steps": len(history) * ((len(train_x) + batch_size - 1) // batch_size),
        "training_samples": len(train_x), "validation_samples": len(val_x),
        "elapsed_seconds": elapsed, "seed": seed, "history": history,
        "checkpoint": str(best_path.relative_to(out_dir)), "checkpoint_sha256": digest(best_path),
        "peak_cuda_allocated_bytes_including_resident_data":
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "finished_utc": now()}
    write_json(metadata_path, result)
    return result


@torch.no_grad()
def encode_tensor(model, values, device, batch_size):
    model.eval()
    outputs = []
    for start in range(0, len(values), batch_size):
        x = torch.as_tensor(values[start:start + batch_size], device=device)
        outputs.append(model.encode(x).detach())
    return torch.cat(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=HERE / "runs/ae_baseline_20261003")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--datasets", nargs="+", choices=["mnist", "etth1"], default=["etth1", "mnist"])
    parser.add_argument("--dimensions", nargs="+", type=int, default=[8, 32])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 51, 71])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    config = {"schema_version": 1, "objective": "deterministic_autoencoder",
        "datasets": args.datasets, "architectures": ["mlp", "cnn", "transformer"],
        "latent_dimensions": args.dimensions, "seeds": args.seeds,
        "ae_epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "optimizer": "Adam", "weight_decay": 0,
        "gradient_clip_norm": 1.0, "ae_selection": "minimum validation reconstruction MSE",
        "ae_early_stopping": False, "hyperparameter_search_candidates": 1,
        "forecast_head_max_epochs": 50, "forecast_head_patience": 8,
        "forecast_head_selection": "minimum validation standardized OT MAE",
        "forecast_encoder_policy": "frozen best-validation AE; no fine-tuning",
        "precision": "float32 tensors; TF32 permitted for CUDA matmul and cuDNN",
        "reproducibility": "fixed seeds and split IDs; cuDNN deterministic; not a cross-platform bitwise guarantee",
        "external_pretraining": False, "training_subset": None,
        "alignment_fit": "training pairs only; ridge capacity selected on validation; no test tuning"}
    config_path = args.run_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Existing run has a different configuration. Use a new --run-dir.")
    write_json(config_path, config)
    provenance_path = args.run_dir / "provenance.json"
    hashes = {p.name: digest(p) for p in HERE.glob("*.py") if p.name != "report.py"}
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text())
        for name in ["train.py", "models.py", "data.py", "evaluate.py"]:
            if name in old["source_sha256"] and old["source_sha256"][name] != hashes.get(name):
                raise RuntimeError(f"Source {name} changed since run started; use a new run directory.")
    else:
        write_json(provenance_path, {"started_utc": now(), "python": sys.version,
            "executable": sys.executable, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "source_sha256": hashes, "command": sys.argv,
            "config_sha256": digest(config_path)})
    manifest = prepare(args.data_dir)
    write_json(args.run_dir / "data_manifest.json", manifest)
    progress = {"run_directory": str(args.run_dir), "started_utc": now(),
        "status": "running", "total_models": len(args.datasets) * len(args.dimensions) * len(args.seeds) * 3,
        "completed_models": 0, "completed_groups": 0}
    try:
        for dataset in args.datasets:
            data = load_dataset(dataset, args.data_dir)
            if dataset == "etth1":
                # The scaler is fitted on raw training records, whose standardized mean is zero.
                data["ot_train_mean_standardized"] = 0.0
            train_x = torch.as_tensor(data["x_train"], device=device)
            val_x = torch.as_tensor(data["x_val"], device=device)
            for dimension in args.dimensions:
                for seed in args.seeds:
                    group_dir = args.run_dir / dataset / f"d{dimension}" / f"seed{seed}"
                    group_dir.mkdir(parents=True, exist_ok=True)
                    progress.update(dataset=dataset, latent_dim=dimension, seed=seed)
                    models, heads, records = {}, {}, {}
                    for architecture in config["architectures"]:
                        progress["architecture"] = architecture
                        seed_all(seed)
                        model = build_model(dataset, architecture, dimension).to(device)
                        print(f"TRAIN {dataset} d={dimension} seed={seed} {architecture}", flush=True)
                        model_dir = group_dir / architecture
                        model_dir.mkdir(exist_ok=True)
                        write_json(model_dir / "model_config.json", {
                            "dataset": dataset, "architecture": architecture, "latent_dim": dimension,
                            "parameters": parameter_counts(model), "model_config": model.config})
                        records[architecture] = fit(model, train_x, val_x, model_dir, config,
                            seed=seed, epochs=args.epochs, progress=progress)
                        model.eval()
                        for parameter in model.parameters():
                            parameter.requires_grad_(False)
                        models[architecture] = model
                        if dataset == "etth1":
                            forecast_train = encode_tensor(model, data["forecast_x_train"], device, args.batch_size)
                            forecast_val = encode_tensor(model, data["forecast_x_val"], device, args.batch_size)
                            target_train = torch.as_tensor(data["forecast_y_train"], device=device)
                            target_val = torch.as_tensor(data["forecast_y_val"], device=device)
                            seed_all(seed + 10000)
                            head = build_forecast_head(dimension).to(device)
                            records[architecture]["forecast_head"] = fit(head, forecast_train,
                                forecast_val, model_dir / "forecast_head", config,
                                train_y=target_train, val_y=target_val, seed=seed + 10000,
                                epochs=50, patience=8, selection_metric="mae", progress=progress)
                            head.eval()
                            for parameter in head.parameters():
                                parameter.requires_grad_(False)
                            heads[architecture] = head
                            del forecast_train, forecast_val, target_train, target_val
                        progress["completed_models"] += 1
                        write_json(args.run_dir / "progress.json", progress)
                    write_json(group_dir / "training_summary.json", records)
                    if not (group_dir / "evaluation.json").exists():
                        from evaluate import evaluate_group
                        progress.update(phase="evaluation", updated_utc=now())
                        write_json(args.run_dir / "progress.json", progress)
                        print(f"EVALUATE {dataset} d={dimension} seed={seed}", flush=True)
                        evaluate_group(group_dir, models, data, str(device), args.batch_size,
                                       forecast_heads=heads if heads else None)
                    progress["completed_groups"] += 1
                    write_json(args.run_dir / "progress.json", progress)
                    del models, heads, model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            del train_x, val_x, data
        progress.update(status="completed", phase="completed", finished_utc=now())
        write_json(args.run_dir / "progress.json", progress)
        print("TRAINING AND HELD-OUT EVALUATION COMPLETED", flush=True)
    except BaseException as error:
        progress.update(status="interrupted", error=repr(error), updated_utc=now())
        write_json(args.run_dir / "progress.json", progress)
        raise


if __name__ == "__main__":
    main()
