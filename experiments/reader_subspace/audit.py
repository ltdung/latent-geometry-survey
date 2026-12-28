"""Paired oracle corrections in the 120 archived affine transfers. No fitting."""
from pathlib import Path
from itertools import permutations
import csv
import json
import hashlib
import os
import platform
import sys

# Avoid loading a second Intel OpenMP runtime via the NumPy MKL backend.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEURAL = ROOT / "experiments/neural"
RUN = NEURAL / "runs/ae_baseline_20261003"
AUDIT = ROOT / "experiments/semantic_audit/results_20261004"
BUNDLE = ROOT / "experiments/consolidation"
sys.path.insert(0, str(NEURAL))
from models import LatentOnlyDecoder

INPUTS = {}
MODELS = ("mlp", "cnn", "transformer")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected=None):
    name = path.relative_to(ROOT).as_posix()
    value = sha(path)
    if expected and value != expected:
        raise ValueError(name)
    INPUTS[name] = value
    return path


def read(path):
    return json.loads(checked(path).read_text(encoding="utf8"))


def index(path, fields, expected):
    with checked(path, expected).open(encoding="utf8", newline="") as stream:
        return {tuple(r[k] for k in fields): r for r in csv.DictReader(stream)}


def decoder(ds, width, folder):
    info = read(folder / "training.json")
    state = torch.load(checked(folder / "best.pt", info["checkpoint_sha256"]),
                       map_location="cpu", weights_only=True)["state_dict"]
    model = LatentOnlyDecoder(ds, width)
    model.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("decoder.")})
    return model.double().eval()


def mse(model, z, x):
    y = model(torch.from_numpy(z))
    return float((y - x).square().mean())


def measure(group, x, ids, transfers, native):
    ds, width, seed = group["dataset"], group["dimension"], group["seed"]
    key = ds, str(width), str(seed)
    part = Path(ds) / f"d{width}" / f"seed{seed}"
    folder = RUN / part
    def archive(name):
        return np.load(checked(folder / name, group["input_hashes"][name]), allow_pickle=False)
    fname = "readouts_and_predictions.npz"
    pred = checked(AUDIT / part / fname, group["output_hashes"][fname])
    with archive("codes.npz") as codes, archive("alignment_maps.npz") as maps, np.load(pred) as probes:
        np.testing.assert_array_equal(codes["ids_test"].astype(str), ids.astype(str))
        z = {m: codes[m+"_test"].astype(float) for m in MODELS}
        for dst in MODELS:
            target = z[dst]
            dec = decoder(ds, width, folder / dst)
            base = mse(dec, target, x)
            expected = native[key+(dst,)]
            # The archive permitted TF32. Recompute all four conditions together in FP64.
            native_delta = abs(base / float(expected["reconstruction_mse"]) - 1)
            prefix = "probe__"+dst+"__"
            scale = probes[prefix+"scale"]
            np.testing.assert_allclose(scale, codes[dst+"_train"].astype(float).std(axis=0))
            if np.any(scale <= 0):
                raise ValueError("Constant coordinate")
            reader = probes[prefix+"matrix"]
            # Raw scores, including any common score shift. Centering is unnecessary
            # because an unpenalized intercept and one-hot training targets fix their sum.
            A = scale[:, None] * reader
            U, s, _ = np.linalg.svd(A, full_matrices=False)
            rank = int((s > s[0]*1e-10).sum())
            if rank != min(width, 9 if ds == "mnist" else 3):
                raise ValueError((part, dst, s))
            P = U[:, :rank] @ U[:, :rank].T
            np.testing.assert_allclose(P @ A, A, atol=1e-10)
            np.testing.assert_allclose(P @ P, P, atol=1e-12)
            for src in MODELS:
                if src == dst:
                    continue
                tag = src+"__to__"+dst+"__affine"
                translated = z[src] @ maps[tag+"__matrix"] + maps[tag+"__bias"]
                e = (translated-target)/scale
                visible = e @ P
                hidden = e - visible
                np.testing.assert_allclose(visible+hidden, e, atol=1e-12)
                np.testing.assert_allclose((visible*hidden).sum(1), 0, atol=1e-9)
                # Remove only the visible residual. This should restore native predictions.
                fix_reader = target + hidden*scale
                # Remove only the null residual. The transferred predictions should persist.
                fix_null = target + visible*scale
                native_pred = probes["native__"+dst]
                shift = probes[prefix+"bias"]
                err1 = np.max(np.abs(fix_reader@reader+shift-native_pred))
                err2 = np.max(np.abs(fix_null@reader+shift-probes[tag]))
                if max(err1, err2) > 1e-9:
                    raise ValueError((err1, err2))
                cross = mse(dec, translated, x)
                expected = transfers[key+(src, dst, "affine")]
                transfer_delta = abs(cross / float(expected["cross_mse"]) - 1)
                if max(native_delta, transfer_delta) > 0.001:
                    raise ValueError((part, tag, native_delta, transfer_delta))
                fix_r = mse(dec, fix_reader, x)
                fix_n = mse(dec, fix_null, x)
                # Fixed before inspecting corrections. This revisits the worked example
                # from the v0.8 review (Fig. 7) with exactly the same direction and ID.
                if (ds,width,seed,src,dst) == ("mnist",32,11,"mlp","cnn"):
                    idx, = np.flatnonzero(ids.astype(str) == "60001")
                    states = np.stack([a[idx] for a in (target,translated,fix_reader,fix_null)])
                    pixels = dec(torch.from_numpy(states)).numpy().reshape(-1,28,28)
                    truth = x[idx].numpy().reshape(28,28)
                    scores = states @ reader + shift
                    np.testing.assert_allclose(scores[[0,1]], scores[[2,3]],atol=1e-11,rtol=0)
                    np.savez(HERE/"digit.npz",images=np.concatenate([truth[None],pixels]),
                             scores=scores, mse=((pixels-truth)**2).mean((1,2)), sample_id=ids[idx])
                yield dict(dataset=ds, width=width, seed=seed, source=src, destination=dst,
                           n=len(ids), rank=rank, null_fraction=np.sum(hidden**2)/np.sum(e**2),
                           native_mse=base, transfer_mse=cross, fix_reader_mse=fix_r,
                           fix_null_mse=fix_n, max_native_drift=err1, max_transfer_drift=err2,
                           native_rel_delta=native_delta, transfer_rel_delta=transfer_delta)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    checked(NEURAL / "models.py")
    frozen = read(BUNDLE / "manifest.json")
    name = "experiments/semantic_audit/results_20261004/summary.json"
    records = read(checked(ROOT/name, frozen["inputs"][name]))["groups"]
    fields = ("dataset", "width", "seed")
    transfers = index(BUNDLE/"transfers.csv", fields+("source","destination","method"),
                      frozen["outputs"]["transfers.csv"])
    native = index(BUNDLE/"encoders.csv", fields+("encoder",), frozen["outputs"]["encoders.csv"])
    output = []
    for ds in ("mnist","etth1"):
        folder = NEURAL/"data/prepared"
        h = read(folder/(ds+"_manifest.json"))["archive"]["sha256"]
        with np.load(checked(folder/(ds+".npz"), h)) as data:
            x = torch.from_numpy(data["x_test"].astype(float))
            ids = data["ids_test"]
        for group in records:
            if group["dataset"] == ds:
                output.extend(measure(group, x, ids, transfers, native))
    expected = {(d,w,k,a,b) for d in ("mnist","etth1") for w in (8,32)
                for k in (11,23,37,51,71) for a,b in permutations(MODELS,2)}
    if len(output) != 120 or {tuple(r[k] for k in fields+("source","destination")) for r in output} != expected:
        raise ValueError("Incomplete coverage")
    out = HERE/"corrections.csv"
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    meta = dict(inputs=INPUTS, files={p.name:sha(p) for p in [out, Path(__file__), HERE/"digit.npz"]},
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__)
    (HERE/"audit.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    for ds in ("mnist","etth1"):
        for width in (8,32):
            rows = [r for r in output if (r["dataset"], r["width"])==(ds,width)]
            print(ds,width,"null share",np.median([r["null_fraction"] for r in rows]))
            for k in ("transfer_mse","fix_reader_mse","fix_null_mse"):
                ratios=np.array([r[k]/r["native_mse"] for r in rows])
                print(k, np.median(ratios), "above native", sum(ratios>1+1e-6))
    print("max score drift",max(max(r["max_native_drift"],r["max_transfer_drift"]) for r in output))


if __name__ == "__main__":
    main()
