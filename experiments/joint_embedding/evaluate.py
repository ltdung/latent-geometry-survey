"""Frozen-code evaluation: semantic readers, post-hoc reconstruction probes and
translation between all six encoders (3 architectures x 2 objectives) of a group.
Maps and readers are fitted on training codes; penalties are chosen on validation."""
import argparse
import json
import torch
from torch import nn

from common import AE_RUN, ARCHS, RUNS, Data, decoder, effective_rank, encode, encoder

RIDGES = (1e-6, 1e-3, 0.1, 1.0)
OBJECTIVES = ("ae", "jepa")


def ridge(x, y, penalty):
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    gram = xc.T @ xc / len(x) + penalty * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    m = torch.linalg.solve(gram, xc.T @ (y - my) / len(x))
    return m, my - mx @ m


def fit_reader(ztr, ytr, zva, yva):
    ztr, zva = ztr.double(), zva.double()
    ytr, yva = (torch.as_tensor(v, device=ztr.device) for v in (ytr, yva))
    center, scale = ztr.mean(0), ztr.std(0).clamp_min(1e-12)
    best = None
    for p in RIDGES:
        m, b = ridge((ztr - center) / scale, ytr, p)
        mse = float(((((zva - center) / scale) @ m + b - yva) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, m / scale[:, None], b - (center / scale) @ m)
    return best[1], best[2]


def score(reader, z, y, labels):
    out = z.double() @ reader[0] + reader[1]
    y = torch.as_tensor(y, device=out.device)
    result = {"mse": float(((out - y) ** 2).mean())}
    if labels is not None:
        result["accuracy"] = float((out.argmax(1) == torch.as_tensor(labels, device=out.device)).double().mean())
    return result


def affine_map(src, dst):
    best = None
    for p in RIDGES:
        m, b = ridge(src["train"], dst["train"], p)
        mse = float(((src["val"] @ m + b - dst["val"]) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, m, b)
    return best[1], best[2]


def procrustes(x, y):
    mx, my = x.mean(0), y.mean(0)
    u, _, vt = torch.linalg.svd((x - mx).T @ (y - my))
    q = u @ vt
    return q, my - mx @ q


def whitener(x):
    mean = x.mean(0)
    values, vectors = torch.linalg.eigh((x - mean).T @ (x - mean) / len(x))
    values = values.clamp_min(values.max() * 1e-8)
    w = vectors @ torch.diag(values ** -0.5) @ vectors.T
    return mean, w, vectors @ torch.diag(values ** 0.5) @ vectors.T


def cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return float(torch.linalg.norm(x.T @ y) ** 2 / (torch.linalg.norm(x.T @ x) * torch.linalg.norm(y.T @ y)))


def load_encoder(data, group, objective, arch, d, seed, device):
    name = data.name
    enc = encoder(name, arch, d).to(device)
    if objective == "ae" and name != "tiny":   # original autoencoders, read only
        path = AE_RUN / name / f"d{d}" / f"seed{seed}" / arch / "best.pt"
        prefix = "encoder."
        state = torch.load(path, map_location=device, weights_only=True)["state_dict"]
    else:
        path = group / f"{objective}_{arch}" / "best.pt"
        prefix = "encoder."
        state = torch.load(path, map_location=device, weights_only=True)
    enc.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    return enc


def fit_probe(data, z, d, seed, device, epochs):
    """A fresh decoder on frozen codes, identical for both objectives."""
    torch.manual_seed(seed + 500)
    net = decoder(data.name, d).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator(device=device).manual_seed(seed + 600)
    ztr = z["train"].float()
    best, state = float("inf"), None
    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(ztr), generator=gen, device=device)
        for i in range(0, len(ztr), 512):
            idx = order[i:i + 512]
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(net(ztr[idx]), data.batch("train", idx)).backward()
            opt.step()
        value = recon(net, data, "val", z["val"])
        if value < best:
            best, state = value, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net.eval()


@torch.no_grad()
def recon(net, data, split, z):
    net.eval()
    total, n = 0.0, len(z)
    for i in range(0, n, 1024):
        idx = torch.arange(i, min(i + 1024, n), device=z.device)
        total += float((net(z[idx].float()) - data.batch(split, idx)).square().mean()) * len(idx)
    return total / n


def evaluate_group(data, run, d, seed, device, probe_epochs):
    group = run / data.name / f"d{d}" / f"seed{seed}"
    out = group / "evaluation.json"
    if out.exists():
        return
    names = [f"{o}_{a}" for o in OBJECTIVES for a in ARCHS]
    codes, readers, probes = {}, {}, {}
    result = {"dataset": data.name, "d": d, "seed": seed, "native": {}, "transfer": {}}
    labels = data.labels["test"] if data.labels else None
    y = data.target["test"]
    for name in names:
        objective, arch = name.split("_")
        enc = load_encoder(data, group, objective, arch, d, seed, device)
        z = {s: encode(enc, data, s).double() for s in ("train", "val", "test")}
        codes[name] = z
        readers[name] = fit_reader(z["train"], data.target["train"], z["val"], data.target["val"])
        probes[name] = fit_probe(data, z, d, seed, device, probe_epochs)
        values = torch.linalg.eigvalsh(torch.cov(z["test"].T)).clamp_min(1e-30)
        result["native"][name] = {**score(readers[name], z["test"], y, labels),
                                  "probe_mse": recon(probes[name], data, "test", z["test"]),
                                  "effective_rank": effective_rank(z["test"]),
                                  "log10_condition": float(torch.log10(values.max() / values.min()))}
    for a in names:
        for b in names:
            if a == b:
                continue
            src, dst = codes[a], codes[b]
            ma, wa, _ = whitener(src["train"])
            mb, wb, cb = whitener(dst["train"])
            q, _ = procrustes((src["train"] - ma) @ wa, (dst["train"] - mb) @ wb)
            maps = {"raw": lambda z: z,
                    "orthogonal": (lambda m, t: lambda z: z @ m + t)(*procrustes(src["train"], dst["train"])),
                    "affine": (lambda m, t: lambda z: z @ m + t)(*affine_map(src, dst)),
                    "whitened_orthogonal": lambda z: (z - ma) @ wa @ q @ cb + mb}
            gen = torch.Generator(device=device).manual_seed(seed + 900)
            perm = torch.randperm(len(dst["train"]), generator=gen, device=device)
            shuffled = {"train": dst["train"][perm], "val": dst["val"]}
            maps["shuffled"] = (lambda m, t: lambda z: z @ m + t)(*affine_map(src, shuffled))
            maps["constant"] = lambda z: dst["train"].mean(0).expand(len(z), -1)
            row = {"cka": cka(src["test"], dst["test"])}
            for key, f in maps.items():
                zt = f(src["test"])
                row[key] = {**score(readers[b], zt, y, labels),
                            "probe_mse": recon(probes[b], data, "test", zt)}
            result["transfer"][f"{a}>{b}"] = row
    out.write_text(json.dumps(result))
    print("evaluated", data.name, d, seed,
          {k: round(v.get("accuracy", v["mse"]), 4) for k, v in result["native"].items()}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--dims", nargs="+", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--probe-epochs", type=int, default=30)
    p.add_argument("--run", default="main")
    a = p.parse_args()
    device = torch.device("cuda")
    for name in a.datasets:
        data = Data(name, device)
        for d in a.dims:
            for seed in a.seeds:
                evaluate_group(data, RUNS / a.run, d, seed, device, a.probe_epochs)
        del data
        torch.cuda.empty_cache()
    print("EVALUATION DONE", flush=True)


if __name__ == "__main__":
    main()
