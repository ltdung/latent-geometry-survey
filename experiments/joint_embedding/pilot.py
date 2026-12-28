"""Choose the SIGReg weight per dataset on validation data only (CNN, d=32, seed 11)."""
import json
import numpy as np
import torch
from common import RUNS, Data, encode, encoder, effective_rank
from train import train_one
from evaluate import fit_reader, score

# MNIST and ETTh1 were extended past the edge that won on the first, three-value grid.
GRIDS = {"mnist": (0.005, 0.02, 0.1, 0.5, 2.5),
         "etth1": (0.0002, 0.001, 0.005, 0.02, 0.1),
         "tiny": (0.005, 0.02, 0.1)}
device = torch.device("cuda")
chosen, record = {}, {}
for name, epochs in (("mnist", 30), ("etth1", 30), ("tiny", 50)):
    data = Data(name, device)
    rows = []
    for lam in GRIDS[name]:
        out = RUNS / f"pilot_{lam}" / name / "d32" / "seed11" / "jepa_cnn"
        train_one(data, "jepa", "cnn", 32, 11, epochs, lam, out, device)
        enc = encoder(name, "cnn", 32).to(device)
        state = torch.load(out / "best.pt", map_location=device)
        enc.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
        z = {s: encode(enc, data, s) for s in ("train", "val")}
        reader = fit_reader(z["train"], data.target["train"], z["val"], data.target["val"])
        row = {"lambda": lam, "val_effective_rank": effective_rank(z["val"]),
               **score(reader, z["val"], data.target["val"], data.labels and data.labels["val"])}
        rows.append(row)
        print(name, row, flush=True)
    key = (lambda r: r["mse"]) if name == "etth1" else (lambda r: -r["accuracy"])
    chosen[name] = min(rows, key=key)["lambda"]
    record[name] = rows
(RUNS / "lambda.json").write_text(json.dumps(chosen))
(RUNS / "pilot.json").write_text(json.dumps(record, indent=1))
print("CHOSEN", chosen)
