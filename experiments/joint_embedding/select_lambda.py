"""Multi-seed, collapse-aware choice of the SIGReg weight; see protocol_lambda.md."""
import json

import numpy as np
import torch

from common import ARCHS, RUNS, Data, encode, encoder, effective_rank
from evaluate import fit_reader, score
from train import train_one

GRID = (0.0002, 0.001, 0.005, 0.02, 0.1, 0.5, 2.5)
SEEDS = (101, 103, 107, 109, 113)
MIN_RANK = 2.0
device = torch.device("cuda")


def run_weight(data, lam):
    rows = []
    for seed in SEEDS:
        for arch in ARCHS:
            out = RUNS / "select" / f"{lam:g}" / data.name / "d32" / f"seed{seed}" / f"jepa_{arch}"
            train_one(data, "jepa", arch, 32, seed, 30, lam, out, device)
            enc = encoder(data.name, arch, 32).to(device)
            state = torch.load(out / "best.pt", map_location=device, weights_only=True)
            enc.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
            z = {s: encode(enc, data, s) for s in ("train", "val")}
            reader = fit_reader(z["train"], data.target["train"], z["val"], data.target["val"])
            rows.append({"lambda": lam, "seed": seed, "arch": arch, "rank": effective_rank(z["val"]),
                         **score(reader, z["val"], data.target["val"], data.labels and data.labels["val"])})
    return rows


def summarize(name, lam, rows):
    key = "mse" if name == "etth1" else "accuracy"
    per_seed = [np.mean([r[key] for r in rows if r["seed"] == s]) for s in SEEDS]
    ranks = {a: float(np.mean([r["rank"] for r in rows if r["arch"] == a])) for a in ARCHS}
    return {"lambda": lam, "score": float(np.mean(per_seed)), "sd": float(np.std(per_seed, ddof=1)),
            "rank": ranks, "admissible": min(ranks.values()) >= MIN_RANK}


def choose(name, table):
    allowed = [t for t in table if t["admissible"]]
    if not allowed:
        raise SystemExit(f"{name}: every weight is rejected as collapsed")
    return (min if name == "etth1" else max)(allowed, key=lambda t: t["score"])["lambda"]


def main():
    record, chosen = {}, {}
    for name in ("etth1", "mnist"):
        data = Data(name, device)
        rows, table, grid = [], [], list(GRID)
        for extended in (False, True):
            for lam in grid[len(table):] if not extended else grid:
                if any(t["lambda"] == lam for t in table):
                    continue
                new = run_weight(data, lam)
                rows += new
                table.append(summarize(name, lam, new))
                print(name, "SUMMARY", table[-1], flush=True)
            best = choose(name, table)
            values = [t["lambda"] for t in table]
            if extended or best not in (min(values), max(values)):
                break
            grid = [best / 5 if best == min(values) else best * 5]
        chosen[name] = best
        record[name] = {"table": sorted(table, key=lambda t: t["lambda"]), "runs": rows}
        (RUNS / "select.json").write_text(json.dumps(record, indent=1))
        print(name, "CHOSEN", best, flush=True)
    path = RUNS / "lambda.json"
    weights = json.loads(path.read_text())
    weights.update(chosen)
    path.write_text(json.dumps(weights))
    print("SELECTION DONE", chosen, flush=True)


if __name__ == "__main__":
    main()
