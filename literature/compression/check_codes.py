"""Finite test-distribution check. No estimation of population mutual information."""
import csv
import hashlib
import itertools
import json
import math
import platform
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
DATA = EXP / "neural" / "data" / "prepared"
RUN = EXP / "neural" / "runs" / "ae_baseline_20261003"
AUDIT = EXP / "semantic_audit" / "results_20261004"
ARCH = ("mlp", "cnn", "transformer")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError("Archive differs from its previous record: " + str(path))
    return np.load(path, allow_pickle=False)


def counts(x):
    flat = x.reshape(len(x), -1)
    if not np.isfinite(flat).all():
        raise ValueError("Missing or infinite values")
    _, n = np.unique(flat, axis=0, return_counts=True)
    p = n / n.sum()
    return len(n), -np.dot(p, np.log2(p))


def main():
    old = read(AUDIT / "summary.json")
    groups = {(g["dataset"], g["dimension"], g["seed"]): g for g in old["groups"]}
    result = {"numpy": np.__version__, "python": platform.python_version(),
              "script_sha256": digest(Path(__file__)), "audit_summary_sha256": digest(AUDIT / "summary.json"),
              "scope": "Uniform empirical distribution on paired test rows, exact numerical equality",
              "groups": []}
    rows = []
    for ds, d in itertools.product(("mnist", "etth1"), (8, 32)):
        m = read(DATA / (ds + "_manifest.json"))
        with checked(DATA / (ds+".npz"), m["archive"]["sha256"]) as data:
            x, ids = data["x_test"], data["ids_test"]
            n = len(ids)
            if counts(x)[0] != n or len(np.unique(ids)) != n:
                raise ValueError("Nonunique inputs or IDs require a different calculation")
        with checked(AUDIT / (ds + "_references.npz"), old["targets"][ds]["reference_sha256"]) as ref:
            np.testing.assert_array_equal(ids, ref["ids_test"])
            y = ref["target_test"]
        key = "accuracy" if ds == "mnist" else "semantic_mse"
        def score(pred):
            if ds == "mnist":
                return float(np.mean(np.argmax(pred, axis=1) == np.argmax(y, axis=1)))
            return float(np.mean((pred-y)**2))
        scores = {"native": [], "identity": [], "affine": [], "reconstruction_mse": []}
        for seed in (11, 23, 37, 51, 71):
            folder = Path(ds) / f"d{d}" / f"seed{seed}"
            g = groups[ds, d, seed]
            if g != read(AUDIT / folder / "metrics.json"):
                raise ValueError("Audit group mismatch")
            if digest(RUN / folder / "evaluation.json") != g["input_hashes"]["evaluation.json"]:
                raise ValueError("Evaluation mismatch")
            stored = read(RUN / folder / "evaluation.json")
            reader = "readouts_and_predictions.npz"
            with checked(RUN / folder / "codes.npz", g["input_hashes"]["codes.npz"]) as codes, \
                 checked(AUDIT / folder / reader, g["output_hashes"][reader]) as q:
                np.testing.assert_array_equal(ids, codes["ids_test"].astype(np.int64))
                z = {name: codes[name+"_test"] for name in ARCH}
                if ds == "mnist":
                    np.testing.assert_array_equal(codes["labels_test"], np.argmax(y, axis=1))
                for a in ARCH:
                    distinct, ent = counts(z[a])
                    if distinct != n:
                        raise ValueError(f"{folder}/{a}: a collision requires joint entropy calculation")
                    np.testing.assert_allclose(ent, math.log2(n), atol=1e-12, rtol=0)
                    scores["native"].append(score(q["native__"+a]))
                    scores["reconstruction_mse"].append(stored["reconstruction"][a]["mse"]["mean"])
                    np.testing.assert_allclose(scores["native"][-1], g["native"][a][key])
                    rows.append(dict(dataset=ds, dimension=d, seed=seed, model=a, n=n,
                                     distinct=distinct, empirical_bits=ent, native_score=scores["native"][-1],
                                     reconstruction_mse=scores["reconstruction_mse"][-1]))
                for a,b in itertools.permutations(ARCH,2):
                    pair = f"{a}__to__{b}"
                    raw = z[a].astype(np.float64) @ q[f"probe__{b}__matrix"] + q[f"probe__{b}__bias"]
                    for method,pred in [("identity",raw),("affine",q[pair+"__affine"])]:
                        value = score(pred)
                        np.testing.assert_allclose(value, g["transfer"][pair][method][key], atol=1e-12)
                        scores[method].append(value)
        # Both marginals and the paired joint have n atoms of equal mass.
        # Hence empirical I(X;Z) = I(Z_A;Z_B) = log2(n) for each observed pair.
        info = dict(dataset=ds, dimension=d, n=n, encoders=len(scores["native"]),
                    directed_pairs=len(scores["affine"]), bits=math.log2(n), metric=key,
                    **{k:float(np.mean(v)) for k,v in scores.items()})
        result["groups"].append(info)
        print(info)
    with (HERE/"code_counts.csv").open("w", newline="", encoding="utf8") as f:
        output = csv.DictWriter(f, fieldnames=rows[0].keys())
        output.writeheader()
        output.writerows(rows)
    result["code_counts_sha256"] = digest(HERE / "code_counts.csv")
    (HERE / "check.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
