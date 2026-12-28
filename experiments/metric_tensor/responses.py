"""Differentiate frozen ETTh1 encoders along two controlled signal edits on CPU."""
from pathlib import Path
import hashlib
import json
import os
import sys

os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
NEURAL = ROOT.parent / "neural"
RUN = NEURAL / "runs" / "ae_baseline_20261003" / "etth1"
AUDIT = ROOT.parent / "semantic_audit" / "results_20261004"
OUT = ROOT / "results"
ARCH = ("mlp", "cnn", "transformer")
GROUPS = [f"d{d}/seed{s}" for d in (8, 32) for s in (11, 23, 37, 51, 71)]
sys.path.insert(0, str(NEURAL))
from models import build_model


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(p, expected):
    if digest(p) != expected:
        raise ValueError(f"Hash mismatch for {p}")


def setup():
    torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(20261225)


def load_model(group, name):
    folder = RUN / group / name
    checkpoint = folder / "best.pt"
    sha = read(folder / "training.json")["checkpoint_sha256"]
    verify(checkpoint, sha)
    model = build_model("etth1", name, int(group.split("/")[0][1:]))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    return model.eval().requires_grad_(False).double(), sha


def inputs():
    p = NEURAL / "data" / "prepared" / "etth1.npz"
    refs = AUDIT / "etth1_references.npz"
    meta = read(AUDIT / "summary.json")["targets"]["etth1"]
    verify(p, read(p.with_name("etth1_manifest.json"))["archive"]["sha256"])
    verify(refs, meta["reference_sha256"])
    split = {}
    with np.load(p) as data, np.load(refs) as ref:
        t = np.arange(96) - 47.5
        edits = np.stack([np.ones(96), t / 47.5])
        measure = np.column_stack([np.eye(96)[-1], np.full(96, 1 / 96), t / (t @ t)])
        scales = ref["target_scale"]
        j = np.array([[1., 1.], [1., 0.], [0., 1 / 47.5]]) / scales[:, None]
        np.testing.assert_allclose((edits @ measure).T / scales[:, None], j, atol=1e-14)
        dirs = torch.zeros((2, 96, 7), dtype=torch.float64)
        dirs[:, :, -1] = torch.from_numpy(edits / float(data["ot_std"]))
        for key in ("train", "test"):
            ids = data[f"ids_{key}"]
            np.testing.assert_array_equal(ref[f"ids_{key}"], ids)
            select = np.linspace(0, len(ids)-1, 256, dtype=int) if key == "train" else np.arange(len(ids))
            x = torch.as_tensor(data[f"x_{key}"][select], dtype=torch.float64)
            raw = x[:, :, -1].numpy() * float(data["ot_std"]) + float(data["ot_mean"])
            truth = (raw @ measure - ref["target_mean"]) / scales
            np.testing.assert_allclose(truth, ref[f"target_{key}"][select], atol=3e-6)
            split[key] = (select, x, ids[select])
    return split, dirs, j, {"prepared": digest(p), "references": digest(refs)}


def extract(model, x, dirs, include_finite):
    # A row per input and edit. Store the transpose of each column Jacobian.
    derivatives, deltas, codes = [], [], []
    for b in x.split(128):
        tangents = []
        for direction in dirs:
            z, dz = torch.func.jvp(model.encode, (b,), (direction.expand_as(b),))
            tangents.append(dz)
        derivatives.append(torch.stack(tangents, dim=1))
        codes.append(z)
        if include_finite:
            deltas.append(torch.stack([model.encode(b + v) - z for v in dirs], dim=1))
    return (torch.cat(codes).numpy(), torch.cat(derivatives).numpy(),
            torch.cat(deltas).numpy() if include_finite else None)


def main():
    setup()
    OUT.mkdir(exist_ok=True)
    split, dirs, target, sources = inputs()
    log = dict(torch=torch.__version__, numpy=np.__version__, python=sys.version,
               reference=target.tolist(), sources=sources, groups={},
               script=digest(Path(__file__)), models_file=digest(NEURAL / "models.py"))
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for group in GROUPS:
            folder = OUT / group
            folder.mkdir(parents=True, exist_ok=True)
            archive = RUN / group / "codes.npz"
            verify(archive, read(AUDIT / "etth1" / group / "metrics.json")["input_hashes"]["codes.npz"])
            info = dict(codes_sha256=digest(archive), encoders={})
            saved = {}
            with np.load(archive) as codes:
                for name in ARCH:
                    model, sha = load_model(group, name)
                    row = dict(checkpoint=sha)
                    for key, (index, x, ids) in split.items():
                        np.testing.assert_array_equal(codes[f"ids_{key}"][index].astype(np.int64), ids)
                        z, jac, delta = extract(model, x, dirs, key == "test")
                        err = float(np.max(np.abs(codes[f"{name}_{key}"][index] - z)))
                        row[f"{key}_max_code_error"] = err
                        # Archived GPU inference permitted TF32. Check overall scale, including
                        # near-zero coordinates, then keep the CPU codes for a consistent base point.
                        relative = float(np.linalg.norm(z - codes[f"{name}_{key}"][index]) / np.linalg.norm(z))
                        row[f"{key}_relative_code_error"] = relative
                        if relative > 0.005:
                            raise ValueError((group, name, key, relative))
                        saved[f"center_{key}_{name}"] = z
                        assert np.isfinite(jac).all()
                        saved[f"{key}_{name}"] = jac
                        saved[f"{key}_indices"] = index
                        if delta is not None:
                            saved[f"finite_{name}"] = delta
                        if key == "train":
                            # Check one independent mixed directional derivative.
                            v = dirs[0] - 0.3 * dirs[1]
                            h = 1e-6
                            fd = ((model.encode(x[:1]+h*v)-model.encode(x[:1]-h*v))/(2*h)).numpy()[0]
                            expected = jac[0, 0] - 0.3 * jac[0, 1]
                            np.testing.assert_allclose(fd, expected, atol=2e-6, rtol=1e-5)
                            row["train_fd_error"] = float(np.max(abs(fd - expected)))
                    info["encoders"][name] = row
            np.savez_compressed(folder / "directions.npz", **saved)
            info["directions_sha256"] = digest(folder / "directions.npz")
            log["groups"][group] = info
            print(group, "done", flush=True)
    (OUT / "extraction.json").write_text(json.dumps(log, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
