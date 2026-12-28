"""Verified MNIST and ETTh1 data for the first GLS neural benchmark.

The ``root`` argument is a data directory, not the repository root.  Its
default is the ``data`` directory next to this module.  Raw files, source
receipts, prepared NPZ archives, and JSON manifests remain under that root.
No torchvision, pandas, model training, or test-set fitting is used.

Public API
----------
prepare(root: Path) -> dict
    Download, verify, prepare both datasets, and return their manifest.
load_dataset(name: str, root: Path) -> dict[str, np.ndarray]
    Load "mnist" or "etth1"; prepare both if the named dataset is absent.

MNIST IDs are official training indices 0..59999, and official test indices
offset by 60000.  ETTh1 reconstruction IDs are the first history row;
forecast IDs are the first target row (the forecast origin).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import sys
from datetime import datetime, timezone
from urllib.request import Request, urlopen

import numpy as np


DEFAULT_ROOT = Path(__file__).resolve().parent / "data"
SCHEMA_VERSION = 1
SPLIT_SEED = 20261003
HISTORY = 96
HORIZON = 96
ETT_PARTITIONS = {"train": (0, 8640), "val": (8640, 11520), "test": (11520, 14400)}
ETT_COLUMNS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
MNIST_BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_MD5_SOURCE = "https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/mnist.py"
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
ETT_COMMIT_API = "https://api.github.com/repos/zhouhaoyi/ETDataset/commits/main"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_file(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_hash(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _request(url: str):
    return urlopen(Request(url, headers={"User-Agent": "GLS-neural-benchmark-data/1.0"}), timeout=45)


def _download(url: str, destination: Path, *, expected_md5: str | None = None,
              limit_bytes: int = 32 * 1024 * 1024) -> dict:
    """Fetch a public data file atomically; validate cached files too."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = destination.with_name(destination.name + ".download.json")
    if destination.exists():
        sha256 = _hash_file(destination)
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            _require(receipt["url"] == url, f"Cached source URL differs for {destination}")
            _require(receipt["sha256"] == sha256, f"Cached SHA-256 mismatch: {destination}")
        else:
            _require(expected_md5 is not None,
                     f"Missing source receipt for unhashed upstream file {destination}")
            receipt = {"url": url, "sha256": sha256, "downloaded_at_utc": None,
                       "note": "Existing file verified against public expected MD5."}
    else:
        print(f"Downloading {destination.name} ...", flush=True)
        temporary = destination.with_name(destination.name + ".part")
        total = 0
        with _request(url) as response, temporary.open("wb") as output:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                total += len(chunk)
                _require(total <= limit_bytes, f"Download exceeds expected size limit: {url}")
                output.write(chunk)
        _require(total > 0, f"Empty download: {url}")
        if expected_md5 is not None:
            _require(_hash_file(temporary, "md5") == expected_md5,
                     f"Public MD5 mismatch for {destination.name}; partial retained for inspection")
        receipt = {"url": url, "sha256": _hash_file(temporary), "downloaded_at_utc": _utc_now()}
        os.replace(temporary, destination)
    if expected_md5 is not None:
        actual_md5 = _hash_file(destination, "md5")
        _require(actual_md5 == expected_md5, f"Public MD5 mismatch for {destination.name}")
        receipt.update(expected_md5=expected_md5, actual_md5=actual_md5,
                       expected_md5_source=MNIST_MD5_SOURCE)
    receipt.update(bytes=destination.stat().st_size, path=destination.name)
    _write_json(receipt_path, receipt)
    return receipt


def _ett_pin(raw_root: Path) -> dict:
    path = raw_root / "source_pin.json"
    if path.exists():
        pin = json.loads(path.read_text(encoding="utf-8"))
    else:
        with _request(ETT_COMMIT_API) as response:
            payload = response.read(2 * 1024 * 1024)
        result = json.loads(payload)
        pin = {"repository": "https://github.com/zhouhaoyi/ETDataset",
               "commit": result["sha"], "resolved_from": ETT_COMMIT_API,
               "upstream_commit_date": result["commit"]["committer"]["date"],
               "pinned_at_utc": _utc_now()}
        _write_json(path, pin)
    _require(re.fullmatch(r"[0-9a-f]{40}", pin["commit"]) is not None, "Invalid ETT commit pin")
    return pin


def _read_idx(path: Path, *, images: bool, expected_count: int) -> np.ndarray:
    """Read only the two known MNIST IDX layouts; reject wrong or partial payloads."""
    with gzip.open(path, "rb") as stream:
        payload = stream.read()
    if images:
        _require(len(payload) >= 16, f"Short IDX image header: {path}")
        magic, count, rows, cols = struct.unpack(">IIII", payload[:16])
        _require((magic, count, rows, cols) == (2051, expected_count, 28, 28),
                 f"Unexpected IDX image header in {path}: {(magic, count, rows, cols)}")
        _require(len(payload) == 16 + count * rows * cols, f"IDX image payload size mismatch: {path}")
        return np.frombuffer(payload, dtype=np.uint8, offset=16).reshape(count, 1, rows, cols)
    _require(len(payload) >= 8, f"Short IDX label header: {path}")
    magic, count = struct.unpack(">II", payload[:8])
    _require((magic, count) == (2049, expected_count), f"Unexpected IDX label header in {path}")
    _require(len(payload) == 8 + count, f"IDX label payload size mismatch: {path}")
    labels = np.frombuffer(payload, dtype=np.uint8, offset=8).astype(np.int64)
    _require(bool(np.all((0 <= labels) & (labels <= 9))), "MNIST labels outside 0..9")
    return labels


def _stratified_mnist_ids(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Proportional 10,000 validation examples using largest-remainder allocation."""
    counts = np.bincount(labels, minlength=10)
    expected = counts.astype(np.float64) * (10000 / 60000)
    allocated = np.floor(expected).astype(np.int64)
    remainder = 10000 - int(allocated.sum())
    # Stable sorting resolves equal fractional remainders by increasing class ID.
    order = np.argsort(-(expected - allocated), kind="stable")
    allocated[order[:remainder]] += 1
    rng = np.random.default_rng(SPLIT_SEED)
    val = np.concatenate([rng.permutation(np.flatnonzero(labels == digit))[:allocated[digit]]
                          for digit in range(10)])
    val = np.sort(val).astype(np.int64)
    is_fit = np.ones(len(labels), dtype=bool)
    is_fit[val] = False
    train = np.flatnonzero(is_fit).astype(np.int64)
    _require(len(train) == 50000 and len(val) == 10000, "Incorrect MNIST fit/validation counts")
    _require(np.intersect1d(train, val).size == 0, "MNIST fit/validation leakage")
    _require(np.array_equal(np.sort(np.concatenate((train, val))), np.arange(60000)),
             "MNIST train partition does not cover the official training set exactly")
    _require(bool(np.all(np.abs(allocated - expected) < 1)), "Validation allocation is not stratified")
    return train, val, allocated


def _save_dataset(root: Path, name: str, arrays: dict[str, np.ndarray], details: dict) -> dict:
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    npz_path = prepared / f"{name}.npz"
    temporary = prepared / f"{name}.npz.tmp"
    # Opening explicitly prevents np.savez from appending another .npz suffix.
    with temporary.open("wb") as output:
        np.savez_compressed(output, **arrays)
    os.replace(temporary, npz_path)
    manifest = {
        "schema_version": SCHEMA_VERSION, "dataset": name, "prepared_at_utc": _utc_now(),
        "preparation_script_sha256": _hash_file(Path(__file__)),
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "archive": {"path": f"prepared/{name}.npz", "sha256": _hash_file(npz_path),
                    "bytes": npz_path.stat().st_size},
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                         "sha256": _array_hash(value)} for key, value in arrays.items()},
        **details,
    }
    _write_json(prepared / f"{name}_manifest.json", manifest)
    return manifest


def _prepare_mnist(root: Path) -> dict:
    raw = root / "raw" / "mnist"
    sources = {filename: _download(MNIST_BASE_URL + filename, raw / filename, expected_md5=md5)
               for filename, md5 in MNIST_FILES.items()}
    train_images = _read_idx(raw / "train-images-idx3-ubyte.gz", images=True, expected_count=60000)
    train_labels = _read_idx(raw / "train-labels-idx1-ubyte.gz", images=False, expected_count=60000)
    test_images = _read_idx(raw / "t10k-images-idx3-ubyte.gz", images=True, expected_count=10000)
    test_labels = _read_idx(raw / "t10k-labels-idx1-ubyte.gz", images=False, expected_count=10000)
    fit_ids, val_ids, val_counts = _stratified_mnist_ids(train_labels)
    arrays = {}
    for split, images, labels, ids in (
        ("train", train_images[fit_ids], train_labels[fit_ids], fit_ids),
        ("val", train_images[val_ids], train_labels[val_ids], val_ids),
        ("test", test_images, test_labels, np.arange(60000, 70000, dtype=np.int64)),
    ):
        x = images.astype(np.float32) / np.float32(255)
        _require(x.dtype == np.float32 and x.shape[1:] == (1, 28, 28), "MNIST image layout mismatch")
        _require(bool(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1), "Invalid MNIST pixel scaling")
        arrays[f"x_{split}"] = x
        arrays[f"labels_{split}"] = labels.astype(np.int64, copy=False)
        arrays[f"ids_{split}"] = ids
    _require(len(np.unique(np.concatenate([arrays[f"ids_{s}"] for s in ETT_PARTITIONS]))) == 70000,
             "MNIST split sample IDs are not disjoint")
    return _save_dataset(root, "mnist", arrays, {
        "sources": sources,
        "split_seed": SPLIT_SEED,
        "split_algorithm": "NumPy PCG64; independent class permutations; proportional largest-remainder validation counts; sorted IDs",
        "normalization": {"method": "fixed uint8 pixel range divided by 255", "fit_on_data": False},
        "sample_id_convention": "Official training index; official test index plus 60000",
        "validation_class_counts": val_counts.tolist(),
        "class_counts": {split: np.bincount(arrays[f"labels_{split}"], minlength=10).tolist()
                         for split in ETT_PARTITIONS},
        "leakage_checks": {"fit_validation_test_ids_disjoint": True,
                           "official_test_not_used_to_fit_or_select_split": True,
                           "labels_used_only_for_split_stratification": True},
        "license_and_origin": "Original MNIST files distributed through the CVDF Google Storage mirror; see https://yann.lecun.org/exdb/mnist/index.html",
    })


def _read_ett(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        _require(header == ["date", *ETT_COLUMNS], f"Unexpected ETTh1 columns: {header}")
        rows = list(reader)
    _require(len(rows) == 17420, f"Expected 17,420 ETTh1 records, got {len(rows)}")
    _require(all(len(row) == 8 for row in rows), "Malformed ETTh1 CSV row")
    times = np.array([row[0] for row in rows], dtype="datetime64[s]")
    values = np.array([[float(value) for value in row[1:]] for row in rows], dtype=np.float64)
    _require(bool(np.isfinite(values).all()), "ETTh1 contains missing/non-finite measurements")
    _require(not bool(np.isnat(times).any()), "ETTh1 contains invalid timestamps")
    _require(bool(np.all(np.diff(times) == np.timedelta64(1, "h"))),
             "ETTh1 timestamps must be unique, chronological, and exactly hourly")
    _require(str(times[0]) == "2016-07-01T00:00:00" and str(times[-1]) == "2018-06-26T19:00:00",
             "ETTh1 timestamp range changed; audit the source before changing protocol")
    return values, times


def _windows(values: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    indices = starts[:, None] + np.arange(length, dtype=np.int64)[None, :]
    return np.ascontiguousarray(values[indices], dtype=np.float32)


def _prepare_etth1(root: Path) -> dict:
    raw = root / "raw" / "etth1"
    raw.mkdir(parents=True, exist_ok=True)
    pin = _ett_pin(raw)
    base_url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{pin['commit']}/"
    source = _download(base_url + "ETT-small/ETTh1.csv", raw / "ETTh1.csv", limit_bytes=8 * 1024 * 1024)
    license_source = _download(base_url + "LICENSE", raw / "LICENSE", limit_bytes=256 * 1024)
    license_text = (raw / "LICENSE").read_text(encoding="utf-8")
    _require("Attribution-NoDerivatives 4.0" in license_text or "by-nd/4.0" in license_text.lower(),
             "Unexpected ETT license text; audit before use")
    values, times = _read_ett(raw / "ETTh1.csv")
    # The only fitted preprocessing statistics use records in [0,8640).
    training_records = values[:8640]
    mean = training_records.mean(axis=0, dtype=np.float64)
    std = training_records.std(axis=0, ddof=0, dtype=np.float64)
    _require(bool(np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0)),
             "ETTh1 training scaler has invalid or constant channels")
    normalized64 = (values - mean) / std
    _require(bool(np.allclose(normalized64[:8640].mean(axis=0), 0, atol=1e-12)),
             "Training scaler mean check failed")
    _require(bool(np.allclose(normalized64[:8640].std(axis=0), 1, atol=1e-12)),
             "Training scaler standard deviation check failed")
    normalized = normalized64.astype(np.float32)
    _require(bool(np.isfinite(normalized).all()), "Standardized ETTh1 values are non-finite")
    arrays = {"channel_mean": mean, "channel_std": std,
              "ot_mean": np.array(mean[-1], dtype=np.float64),
              "ot_std": np.array(std[-1], dtype=np.float64),
              "record_timestamps_unix": times.astype(np.int64)}
    split_details = {}
    target_ranges = []
    for split, (begin, end) in ETT_PARTITIONS.items():
        # IDs are first row, and each reconstruction history stays in its partition.
        starts = np.arange(begin, end - HISTORY + 1, dtype=np.int64)
        _require(int(starts[0]) >= begin and int(starts[-1]) + HISTORY <= end,
                 f"Reconstruction window crosses the {split} partition")
        arrays[f"x_{split}"] = _windows(normalized, starts, HISTORY)
        arrays[f"ids_{split}"] = starts
        # Forecast IDs are first target row. Validation/test may borrow prior history.
        first_origin = max(begin, HISTORY)
        origins = np.arange(first_origin, end - HORIZON + 1, dtype=np.int64)
        _require(int(origins[0]) >= begin and int(origins[-1]) + HORIZON <= end,
                 f"Forecast target crosses the {split} partition")
        _require(int(origins[0]) - HISTORY >= 0, "Forecast history predates the dataset")
        history_starts = origins - HISTORY
        arrays[f"forecast_x_{split}"] = _windows(normalized, history_starts, HISTORY)
        arrays[f"forecast_y_{split}"] = _windows(normalized[:, -1], origins, HORIZON)
        arrays[f"forecast_ids_{split}"] = origins
        _require(arrays[f"forecast_y_{split}"].shape == (len(origins), HORIZON),
                 "ETTh1 forecast must have only OT targets")
        _require(bool(np.all(history_starts + HISTORY == origins)),
                 "Forecast context must end strictly before the first target")
        target_ranges.append((int(origins[0]), int(origins[-1]) + HORIZON))
        split_details[split] = {
            "record_interval": [begin, end], "interval_convention": "zero-based half-open",
            "record_first_timestamp": str(times[begin]), "record_last_timestamp": str(times[end - 1]),
            "reconstruction_count": len(starts), "reconstruction_start_first_last": [int(starts[0]), int(starts[-1])],
            "forecast_count": len(origins), "forecast_origin_first_last": [int(origins[0]), int(origins[-1])],
            "forecast_history_first_row": int(history_starts[0]),
            "forecast_target_interval": list(target_ranges[-1]),
        }
        # Direct checks catch accidental axis/channel mistakes in vectorized windows.
        _require(np.array_equal(arrays[f"x_{split}"][0], normalized[begin:begin + HISTORY]),
                 "ETTh1 reconstruction window indexing mismatch")
        _require(np.array_equal(arrays[f"forecast_y_{split}"][0],
                                normalized[first_origin:first_origin + HORIZON, -1]),
                 "ETTh1 target is not the next OT horizon")
    _require(all(left[1] <= right[0] for left, right in zip(target_ranges, target_ranges[1:])),
             "Forecast target records leak across temporal partitions")
    for prefix in ("ids_", "forecast_ids_"):
        ids = [arrays[prefix + split] for split in ETT_PARTITIONS]
        _require(np.unique(np.concatenate(ids)).size == sum(map(len, ids)),
                 f"ETTh1 {prefix} identifiers overlap across splits")
    return _save_dataset(root, "etth1", arrays, {
        "sources": {"data": source, "license": license_source}, "source_pin": pin,
        "columns": list(ETT_COLUMNS), "target_column": "OT", "history": HISTORY, "horizon": HORIZON,
        "record_count": len(values), "excluded_record_interval": [14400, len(values)],
        "timestamp_timezone": "Source clock labels; no timezone inferred or converted",
        "timestamp_storage": "Naive source labels encoded as datetime64[s] integer offsets for indexing only",
        "normalization": {"fit_record_interval": [0, 8640], "standard_deviation_ddof": 0,
                          "computation_dtype": "float64", "stored_signal_dtype": "float32",
                          "mean": mean.tolist(), "std": std.tolist()},
        "split_windows": split_details,
        "reconstruction_id_convention": "First history row in source CSV, excluding header",
        "forecast_id_convention": "First target row in source CSV, excluding header",
        "leakage_checks": {"scaler_fit_only_on_training_records": True,
                           "reconstruction_histories_wholly_within_partition": True,
                           "forecast_targets_wholly_within_partition": True,
                           "forecast_context_strictly_before_target": True,
                           "prior_partition_history_allowed_for_validation_and_test_forecasts": True,
                           "no_future_covariates_or_targets_in_forecast_context": True,
                           "split_ids_and_target_record_intervals_disjoint": True},
        "license": "CC BY-ND 4.0; original LICENSE retained next to raw CSV; prepared arrays are local research artifacts",
    })


def prepare(root: Path = DEFAULT_ROOT) -> dict:
    """Download and prepare both datasets reproducibly; no model training."""
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for name, builder in (("mnist", _prepare_mnist), ("etth1", _prepare_etth1)):
        manifest_path = root / "prepared" / f"{name}_manifest.json"
        archive_path = root / "prepared" / f"{name}.npz"
        if manifest_path.exists() and archive_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (previous.get("schema_version") == SCHEMA_VERSION
                    and previous.get("preparation_script_sha256") == _hash_file(Path(__file__))):
                _require(previous["archive"]["sha256"] == _hash_file(archive_path),
                         f"Prepared archive hash mismatch: {archive_path}")
                for receipt in previous["sources"].values():
                    raw_path = root / "raw" / name / receipt["path"]
                    _require(raw_path.exists() and _hash_file(raw_path) == receipt["sha256"],
                             f"Raw source hash mismatch: {raw_path}")
                datasets[name] = previous
                print(f"Verified prepared {name}: {archive_path.name}", flush=True)
                continue
        datasets[name] = builder(root)
        counts = {split: datasets[name]["arrays"][f"x_{split}"]["shape"][0]
                  for split in ETT_PARTITIONS}
        print(f"Prepared {name}: {counts}", flush=True)
    combined = {"schema_version": SCHEMA_VERSION, "last_verified_at_utc": _utc_now(),
                "root": str(root), "datasets": datasets}
    _write_json(root / "manifest.json", combined)
    return combined


def load_dataset(name: str, root: Path = DEFAULT_ROOT) -> dict[str, np.ndarray]:
    """Return named prepared arrays.  Keys/shapes are described in the module docstring."""
    name = name.lower()
    if name not in {"mnist", "etth1"}:
        raise ValueError(f"Unknown dataset {name!r}; expected 'mnist' or 'etth1'")
    root = Path(root).expanduser().resolve()
    archive = root / "prepared" / f"{name}.npz"
    manifest_path = root / "prepared" / f"{name}_manifest.json"
    if not archive.exists() or not manifest_path.exists():
        prepare(root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(manifest["schema_version"] == SCHEMA_VERSION, "Prepared data schema mismatch")
    _require(_hash_file(archive) == manifest["archive"]["sha256"], "Prepared data SHA-256 mismatch")
    with np.load(archive, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Download, verify, and prepare both datasets")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Data directory containing raw/ and prepared/")
    args = parser.parse_args()
    if not args.prepare:
        parser.error("Specify --prepare to download and prepare MNIST and ETTh1")
    manifest = prepare(args.root)
    print(json.dumps({"root": manifest["root"], "datasets": list(manifest["datasets"]),
                      "manifest": str(Path(manifest["root"]) / "manifest.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
