"""Train encoders. Resumable: finished models are skipped, partial ones resume.

  python train.py --datasets mnist etth1 --objectives jepa --dims 8 32 --seeds 11 23 37 51 71
  python train.py --datasets tiny --objectives ae jepa --dims 32 128 --seeds 11 23 37
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from torch import nn

from common import (ARCHS, RUNS, Data, decoder, effective_rank, encode, encoder, mask_views,
                    predictor, sigreg, warmup_cosine)


def replace(tmp, target):
    for attempt in range(50):
        try:
            return tmp.replace(target)
        except PermissionError:
            time.sleep(0.2)
    tmp.replace(target)


def train_one(data, objective, arch, d, seed, epochs, lam, out, device):
    done = out / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    tiny = data.name == "tiny"
    nets = nn.ModuleDict({"encoder": encoder(data.name, arch, d),
                          "head": decoder(data.name, d) if objective == "ae" else predictor(d)}).to(device)
    n, bs = len(data.x["train"]), 512
    steps = (n + bs - 1) // bs
    if tiny:
        opt = torch.optim.AdamW(nets.parameters(), lr=1e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: warmup_cosine(s, steps * epochs, 3 * steps))
    else:  # same optimizer settings as the original autoencoders
        opt = torch.optim.Adam(nets.parameters(), lr=1e-3)
        sched = None
    gen = torch.Generator(device=device).manual_seed(seed + 100000)
    history, start, best, elapsed = [], 0, float("inf"), 0.0
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        nets.load_state_dict(ck["nets"]), opt.load_state_dict(ck["opt"])
        if sched:
            sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu()), torch.set_rng_state(ck["cpu"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda"]])
        history, start, best, elapsed = ck["history"], ck["epoch"], ck["best"], ck["elapsed"]
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=tiny)
    for epoch in range(start + 1, epochs + 1):
        t0 = time.perf_counter()
        nets.train()
        order = torch.randperm(n, generator=gen, device=device)
        sums = torch.zeros(2, device=device)
        for i in range(0, n, bs):
            x = data.batch("train", order[i:i + bs])
            opt.zero_grad(set_to_none=True)
            if objective == "ae":
                with amp:
                    out_x = nets["head"](nets["encoder"](x))
                loss = nn.functional.mse_loss(out_x.float(), x)
                parts = (loss, loss * 0)
            else:
                context, params = mask_views(x, data.name, gen)
                with amp:
                    z = nets["encoder"](torch.cat([x, context]))
                    z_full, z_ctx = z.float().chunk(2)
                    guess = nets["head"](torch.cat([z_ctx, params], 1))
                prediction = nn.functional.mse_loss(guess.float(), z_full)
                gauss = 0.5 * (sigreg(z_full) + sigreg(z_ctx))
                loss = prediction + lam * gauss
                parts = (prediction, gauss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0)
            opt.step()
            if sched:
                sched.step()
            sums += torch.stack([p.detach() for p in parts]) * len(x)
        a, b = (sums / n).tolist()
        if not np.isfinite(a + b):
            raise RuntimeError(f"non-finite loss in {out}")
        record = {"epoch": epoch, "train_loss": a, "train_sigreg": b}
        if objective == "ae":  # keep the best validation reconstruction, as in the original runs
            nets.eval()
            with torch.no_grad():
                m = len(data.x["val"])
                total = 0.0
                for i in range(0, m, 1024):
                    x = data.batch("val", torch.arange(i, min(i + 1024, m), device=device))
                    total += float((nets["head"](nets["encoder"](x)) - x).square().mean()) * len(x)
            record["val_mse"] = total / m
            if record["val_mse"] < best:
                best = record["val_mse"]
                torch.save(nets.state_dict(), out / "best.pt")
        elif epoch == epochs or epoch % 10 == 0:
            record["val_effective_rank"] = effective_rank(encode(nets["encoder"], data, "val"))
        history.append(record)
        elapsed += time.perf_counter() - t0
        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"{out.parent.parent.parent.name} d={d} s={seed} {objective}_{arch} "
                  f"ep {epoch}/{epochs} {record} {time.perf_counter() - t0:.1f}s", flush=True)
        if epoch % 5 == 0 and epoch < epochs:
            torch.save({"nets": nets.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched else None, "gen": gen.get_state(),
                        "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                        "history": history, "epoch": epoch, "best": best, "elapsed": elapsed},
                       out / "latest.tmp")
            replace(out / "latest.tmp", latest)
    if objective == "jepa":  # no validation-based choice: the final weights are used
        torch.save(nets.state_dict(), out / "best.pt")
    result = {"dataset": data.name, "objective": objective, "arch": arch, "d": d, "seed": seed,
              "epochs": epochs, "lambda": lam if objective == "jepa" else None, "seconds": elapsed,
              "encoder_parameters": sum(p.numel() for p in nets["encoder"].parameters()),
              "history": history}
    done.write_text(json.dumps(result, indent=1))
    latest.unlink(missing_ok=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["mnist"])
    p.add_argument("--objectives", nargs="+", default=["jepa"])
    p.add_argument("--archs", nargs="+", default=list(ARCHS))
    p.add_argument("--dims", nargs="+", type=int, default=[32])
    p.add_argument("--seeds", nargs="+", type=int, default=[11])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lam", type=float, default=None, help="default: value in lambda.json")
    p.add_argument("--run", default="main")
    a = p.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    chosen = RUNS / "lambda.json"
    for name in a.datasets:
        data = Data(name, device)
        lam = a.lam if a.lam is not None else (
            json.loads(chosen.read_text())[name] if "jepa" in a.objectives else 0.0)
        for d in a.dims:
            for seed in a.seeds:
                for objective in a.objectives:
                    for arch in a.archs:
                        out = RUNS / a.run / name / f"d{d}" / f"seed{seed}" / f"{objective}_{arch}"
                        train_one(data, objective, arch, d, seed, a.epochs, lam, out, device)
        del data
        torch.cuda.empty_cache()
    print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
