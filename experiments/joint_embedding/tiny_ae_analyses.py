"""The autoencoder analyses of the main study, applied to the saved Tiny ImageNet
autoencoders (no training): native errors, code exchange through the destination
decoder, fixed readers, affine vs Procrustes, conditioning and reader gain, and
oracle reader corrections. Checks itself against the earlier evaluation.json.
With --tables-only it rebuilds the two LaTeX tables from the saved results."""
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from common import ARCHS, RUNS, Data, decoder, effective_rank, encode, encoder
from evaluate import affine_map, cka, fit_reader, procrustes, score

OUT = Path(__file__).resolve().parents[2] / "results" / "joint_embedding"
DIMS, SEEDS = (32, 128), (11, 23, 37)


@torch.no_grad()
def errors(net, data, z):
    """Per-image reconstruction MSE of decoder(z) on the test split."""
    out = []
    for i in range(0, len(z), 512):
        idx = torch.arange(i, min(i + 512, len(z)), device=z.device)
        out.append((net(z[idx].float()) - data.batch("test", idx)).square().mean((1, 2, 3)))
    return torch.cat(out).double()


def main():
    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    data = Data("tiny", device)
    y, labels = data.target["test"], torch.as_tensor(data.labels["test"], device=device)
    native, transfers = [], []
    for d in DIMS:
        for seed in SEEDS:
            group = RUNS / "main" / "tiny" / f"d{d}" / f"seed{seed}"
            stored = json.loads((group / "evaluation.json").read_text())
            enc, dec, codes, readers, base = {}, {}, {}, {}, {}
            for a in ARCHS:
                state = torch.load(group / f"ae_{a}" / "best.pt", map_location=device, weights_only=True)
                done = json.loads((group / f"ae_{a}" / "done.json").read_text())
                enc[a], dec[a] = encoder("tiny", a, d).to(device).eval(), decoder("tiny", d).to(device).eval()
                enc[a].load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
                dec[a].load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})
                codes[a] = {s: encode(enc[a], data, s).double() for s in ("train", "val", "test")}
                z = codes[a]
                readers[a] = fit_reader(z["train"], data.target["train"], z["val"], data.target["val"])
                base[a] = errors(dec[a], data, z["test"])
                s = score(readers[a], z["test"], y, data.labels["test"])
                assert abs(s["accuracy"] - stored["native"]["ae_" + a]["accuracy"]) < 2e-3, (d, seed, a)
                scores = z["test"] @ readers[a][0] + readers[a][1]
                values = torch.linalg.eigvalsh(torch.cov(z["test"].T)).clamp_min(0)
                native.append(dict(
                    d=d, seed=seed, model=a, recon=float(base[a].mean()), accuracy=s["accuracy"], mse=s["mse"],
                    cyclic_accuracy=float((torch.roll(scores, 1, 1).argmax(1) == labels).double().mean()),
                    encoder_parameters=done["encoder_parameters"],
                    decoder_parameters=sum(p.numel() for p in dec[a].parameters()),
                    epoch=min(done["history"], key=lambda r: r["val_mse"])["epoch"],
                    rank=int(torch.linalg.matrix_rank(z["test"] - z["test"].mean(0))),
                    effective_rank=effective_rank(z["test"]), top_share=float(values.max() / values.sum())))
            for src, dst in permutations(ARCHS, 2):
                zs, zd = codes[src], codes[dst]
                target = zd["test"]
                theta, shift = readers[dst]
                maps = {"raw": (torch.eye(d, dtype=torch.float64, device=device), 0),
                        "orthogonal": procrustes(zs["train"], zd["train"]),
                        "affine": affine_map(zs, zd)}
                gen = torch.Generator(device=device).manual_seed(seed + 900)
                perm = torch.randperm(len(zd["train"]), generator=gen, device=device)
                maps["shuffled"] = affine_map(zs, {"train": zd["train"][perm], "val": zd["val"]})
                maps["constant"] = (torch.zeros(d, d, dtype=torch.float64, device=device), zd["train"].mean(0))
                row = dict(d=d, seed=seed, source=src, destination=dst, cka=cka(zs["test"], zd["test"]),
                           native_recon=float(base[dst].mean()))
                for name, (m, t) in maps.items():
                    zt = zs["test"] @ m + t
                    row[name] = dict(recon=float(errors(dec[dst], data, zt).mean()),
                                     **score(readers[dst], zt, y, data.labels["test"]))
                old = stored["transfer"][f"ae_{src}>ae_{dst}"]["affine"]["accuracy"]
                assert abs(row["affine"]["accuracy"] - old) < 3e-3, (d, seed, src, dst)
                m, t = maps["affine"]
                row["kappa"] = float(torch.linalg.cond(m))
                row["gain_affine"] = float(torch.linalg.matrix_norm(m @ theta, 2))
                row["gain_orthogonal"] = float(torch.linalg.matrix_norm(maps["orthogonal"][0] @ theta, 2))
                # oracle corrections, as in the MNIST and ETTh1 audit
                scale = zd["train"].std(0, unbiased=False)
                u, sv, _ = torch.linalg.svd(scale[:, None] * theta, full_matrices=False)
                rank = int((sv > sv[0] * 1e-10).sum())
                p = u[:, :rank] @ u[:, :rank].T
                e = (zs["test"] @ m + t - target) / scale
                seen = e @ p
                hidden = e - seen
                fix_scores, fix_null = target + hidden * scale, target + seen * scale
                assert float((fix_scores @ theta - target @ theta).abs().max()) < 1e-7
                row.update(reader_rank=rank, null_share=float(hidden.square().sum() / e.square().sum()),
                           fix_scores=float(errors(dec[dst], data, fix_scores).mean()),
                           fix_null=float(errors(dec[dst], data, fix_null).mean()))
                transfers.append(row)
            print("done", d, seed, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tiny_ae_results.json").write_text(json.dumps(dict(native=native, transfers=transfers)))
    summarize(native, transfers)
    write_tables(native, transfers)


def write_tables(native, transfers):
    names = {"mlp": "MLP", "cnn": "CNN", "transformer": "Transf."}
    short = {"mlp": "M", "cnn": "C", "transformer": "T"}
    maps = ("raw", "orthogonal", "affine", "shuffled", "constant")
    mean = lambda rows, f: float(np.mean([f(r) for r in rows]))
    head = [r"\begin{tabular}{@{}rlrrrrrr@{}}", r"\toprule"]
    cap = head + [r"$d$ & Model & Encoder & Decoder & Epoch & Rank & $r_{\rm eff}$ & Top (\%) \\", r"\midrule"]
    cross = head + [r"$d$ & Pair & CKA & Raw & Orth. & Affine & Shuffled & Constant \\", r"\midrule"]
    for d in DIMS:
        for a in ARCHS:
            m = [r for r in native if r["d"] == d and r["model"] == a]
            cap.append(f"{d if a == ARCHS[0] else ''} & {names[a]} & {m[0]['encoder_parameters']:,} & "
                       f"{m[0]['decoder_parameters']:,} & {mean(m, lambda r: r['epoch']):.1f} & {min(r['rank'] for r in m)} & "
                       f"{mean(m, lambda r: r['effective_rank']):.2f} & {100 * mean(m, lambda r: r['top_share']):.1f} \\\\")
        for i, (a, b) in enumerate(permutations(ARCHS, 2)):
            m = [r for r in transfers if r["d"] == d and r["source"] == a and r["destination"] == b]
            ratios = " & ".join(f"{mean(m, lambda r: r[k]['recon'] / r['native_recon']):.3f}" for k in maps)
            cross.append(f"{d if i == 0 else ''} & {short[a]}$\\to${short[b]} & {mean(m, lambda r: r['cka']):.3f} & {ratios} \\\\")
        if d == DIMS[0]:
            cap.append(r"\addlinespace[4pt]")
            cross.append(r"\addlinespace[4pt]")
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for name, lines in (("tiny_capacity", cap), ("tiny_cross", cross)):
        text = "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
        (OUT / "tables" / f"{name}.tex").write_text("% Generated from tiny_ae_results.json\n" + text, newline="\n")


def summarize(native, transfers):
    for d in DIMS:
        n = [r for r in native if r["d"] == d]
        t = [r for r in transfers if r["d"] == d]
        mean = lambda rows, f: float(np.mean([f(r) for r in rows]))
        print(f"\n=== d={d}: {len(n)} models, {len(t)} transfers")
        for a in ARCHS:
            m = [r for r in n if r["model"] == a]
            rec = [r["recon"] for r in m]
            print(f"{a:12s} recon {np.mean(rec):.4f} +- {np.std(rec, ddof=1):.4f} acc {100*mean(m, lambda r: r['accuracy']):.2f}"
                  f" params {m[0]['encoder_parameters']} {m[0]['decoder_parameters']} epoch {mean(m, lambda r: r['epoch']):.1f}"
                  f" rank {min(r['rank'] for r in m)} reff {mean(m, lambda r: r['effective_rank']):.2f} top {100*mean(m, lambda r: r['top_share']):.1f}")
        print("acc native %.2f cyclic %.2f" % (100*mean(n, lambda r: r["accuracy"]), 100*mean(n, lambda r: r["cyclic_accuracy"])))
        for k in ("raw", "orthogonal", "affine", "shuffled", "constant"):
            print(f"{k:10s} acc {100*mean(t, lambda r: r[k]['accuracy']):.2f} mse {mean(t, lambda r: r[k]['mse']):.5f}"
                  f" recon {mean(t, lambda r: r[k]['recon']):.4f} ratio {mean(t, lambda r: r[k]['recon']/r['native_recon']):.3f}"
                  f" ratio range {min(r[k]['recon']/r['native_recon'] for r in t):.2f}-{max(r[k]['recon']/r['native_recon'] for r in t):.2f}")
        better = lambda f: sum(f(r) for r in t)
        print("affine beats Procrustes: recon", better(lambda r: r["affine"]["recon"] < r["orthogonal"]["recon"]),
              "target", better(lambda r: r["affine"]["mse"] < r["orthogonal"]["mse"]),
              "both", better(lambda r: r["affine"]["recon"] < r["orthogonal"]["recon"] and r["affine"]["mse"] < r["orthogonal"]["mse"]),
              "of", len(t))
        print("affine worse than raw (target MSE):", better(lambda r: r["affine"]["mse"] > r["raw"]["mse"]))
        print("kappa %.4g gain_aff %.3f gain_orth %.3f aff>orth %d" % (
            np.median([r["kappa"] for r in t]), np.median([r["gain_affine"] for r in t]),
            np.median([r["gain_orthogonal"] for r in t]), better(lambda r: r["gain_affine"] > r["gain_orthogonal"])))
        ratio = lambda k: [r[k] / r["native_recon"] for r in t]
        aff = [r["affine"]["recon"] / r["native_recon"] for r in t]
        print("unseen: rank %d null %.1f affine %.3f fix_scores %.3f fix_null %.3f above %d" % (
            t[0]["reader_rank"], 100*np.median([r["null_share"] for r in t]), np.median(aff),
            np.median(ratio("fix_scores")), np.median(ratio("fix_null")), sum(v > 1 + 1e-6 for v in ratio("fix_scores"))))
        print("cka", round(mean(t, lambda r: r["cka"]), 3))


if __name__ == "__main__":
    if "--tables-only" in sys.argv:
        saved = json.loads((OUT / "tiny_ae_results.json").read_text())
        write_tables(saved["native"], saved["transfers"])
    else:
        main()
