"""Controlled post-processing of archived affine maps, without updating encoders or readers."""
import csv
from pathlib import Path
from itertools import permutations
from responses import (ARCH, GROUPS, RUN, OUT, ROOT, AUDIT, setup, digest, verify,
                       inputs, load_model, read, np, torch, json)
import scipy
from scipy.optimize import minimize, check_grad

WEIGHTS = {"affine": (0., 0.), "tensor": (1., 0.), "signed": (0., 1.), "both": (.5, .5)}


def gram(y):
    # y[i] is 2 x 3 (the transpose of the displayed Jacobian)
    return y @ y.swapaxes(-2, -1)


def relative(y, ref):
    return float(np.sqrt(np.mean(np.sum((y-ref)**2, axis=(-2, -1))) / np.sum(ref**2)))


def fit(x, y, a, b, ridge, reader, derivatives, target, weights, check=False):
    """Optimize in coordinates that make the increase in paired ridge loss quadratic."""
    mx = x.mean(axis=0)
    xc = x - mx
    yc = y - y.mean(axis=0)
    h = xc.T @ xc / len(x) + ridge * np.eye(x.shape[1])
    np.testing.assert_allclose(h @ a, xc.T @ yc / len(x), rtol=1e-6, atol=2e-8)
    np.testing.assert_allclose(mx @ a + b, y.mean(axis=0), atol=1e-7)
    if weights == (0., 0.):
        return a, b, 0., 0
    base = np.sum((xc @ a - yc)**2) / len(x) + ridge * np.sum(a*a)
    # For a fixed change in reader outputs, only the projection onto its column
    # space can lower the objective. Work there and undo both coordinate changes.
    basis = np.linalg.qr(reader, mode="reduced")[0]
    left = np.linalg.inv(np.linalg.cholesky(h).T) * np.sqrt(base)
    d = derivatives @ left
    r = basis.T @ reader
    start = derivatives @ a @ reader
    g = gram(target)
    norm_g, norm_j = np.sum(g*g), np.sum(target*target)
    wt, ws = weights

    def objective(flat):
        u = flat.reshape(a.shape[0], reader.shape[1])
        j = start + (d @ u) @ r
        error_g = gram(j) - g
        error_j = j - target
        n = len(j)
        loss = (flat @ flat + wt * np.sum(error_g**2) / (n*norm_g)
                + ws * np.sum(error_j**2) / (n*norm_j))
        grad_j = 4 * wt * (error_g @ j) / norm_g + 2 * ws * error_j / norm_j
        grad = 2*u + (d.swapaxes(-2, -1) @ grad_j).mean(axis=0) @ r.T
        return loss, grad.ravel()

    init = np.zeros(a.shape[0] * reader.shape[1])
    if check:
        v = np.random.default_rng(20261226).normal(size=init.size) * 0.002
        err = check_grad(lambda p: objective(p)[0], lambda p: objective(p)[1], v)
        if err > 1e-4 * (1 + np.linalg.norm(objective(v)[1])):
            raise ArithmeticError(("gradient error", err))
    result = minimize(objective, init, jac=True, method="L-BFGS-B",
                      options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    if not result.success or result.fun > objective(init)[0] + 1e-10:
        raise ArithmeticError(str(result.message))
    delta = left @ result.x.reshape(a.shape[0], -1) @ basis.T
    shift = result.x @ result.x
    np.testing.assert_allclose(np.sum(delta * (h @ delta)) / base, shift, atol=1e-8)
    return a + delta, b - mx @ delta, float(shift), int(result.nit)


def score(j, finite, pred, truth, target):
    g = gram(j)
    denom = np.sqrt(g[:, 0, 0]*g[:, 1, 1])
    good = denom > 1.e-14
    angle = np.degrees(np.arccos(np.clip(g[good, 0, 1]/denom[good], -1., 1.)))
    gt = gram(target)
    ref_angle = np.degrees(np.arccos(gt[0, 1]/np.sqrt(gt[0, 0]*gt[1, 1])))
    return dict(tensor_error=relative(g, gt), signed_error=relative(j, target),
                finite_error=relative(finite, target), semantic_mse=float(np.mean((pred-truth)**2)),
                angle_mae_deg=float(np.mean(abs(angle-ref_angle))), undefined_angles=int((~good).sum()))


def main():
    setup()
    split, _, ref, _ = inputs()
    target = ref.T
    info = read(OUT / "extraction.json")
    verify(ROOT / "responses.py", info["script"])
    np.testing.assert_allclose(target.T, info["reference"])
    rows, native = [], []
    with np.load(AUDIT / "etth1_references.npz") as refs:
        truth = refs["target_test"]
    test_x = split["test"][1]
    sample = np.linspace(0, len(test_x)-1, 12, dtype=int)
    demo = dict(reference=ref.tolist(), ids=split["test"][2][sample].tolist(), methods=[],
                context="ETTh1 · MLP to CNN · 32 latent coordinates · seed 11. Twelve evenly spaced test histories. The fitted maps use training derivatives only. The sign switch is a mathematical control.")
    for group in GROUPS:
        folder = OUT / group
        probes = AUDIT / "etth1" / group
        original = RUN / group
        metrics = read(probes / "metrics.json")
        verify(folder / "directions.npz", info["groups"][group]["directions_sha256"])
        for filename, sha in metrics["input_hashes"].items():
            verify(original / filename, sha)
        probe_file = probes / "readouts_and_predictions.npz"
        verify(probe_file, metrics["output_hashes"][probe_file.name])
        report = read(original / "evaluation.json")
        def arrays(p):
            with np.load(p) as data:
                return {k: data[k].astype(float) for k in data.files if data[k].dtype.kind == "f"}
        probes_np = arrays(probe_file)
        maps = arrays(original / "alignment_maps.npz")
        train = arrays(original / "codes.npz")
        responses = arrays(folder / "directions.npz")
        with np.load(folder / "directions.npz") as archive:
            for key in ("train", "test"):
                np.testing.assert_array_equal(archive[f"{key}_indices"], split[key][0])
        dim, seed = metrics["dimension"], metrics["seed"]
        display = dim == 32 and seed == 11
        saved = {}
        decoder = {name: load_model(group, name)[0].decoder for name in ARCH}

        def add_method(label, j):
            demo["methods"].append(dict(name=label, j=j[sample].swapaxes(1, 2).tolist()))

        for name in ARCH:
            r = probes_np[f"probe__{name}__matrix"]
            c = probes_np[f"probe__{name}__bias"]
            j = responses[f"test_{name}"] @ r
            np.testing.assert_allclose(gram(j), gram(-j), atol=0.)
            saved[f"{name}_native"] = j
            native.append(dict(d=dim, seed=seed, model=name, **score(
                j, responses[f"finite_{name}"] @ r, responses[f"center_test_{name}"] @ r+c, truth, target)))
        for source, dest in permutations(ARCH, 2):
            pair = f"{source}__to__{dest}"
            key = f"{pair}__affine"
            a, b = maps[key+"__matrix"], maps[key+"__bias"]
            ridge = report["pairwise"][pair]["methods"]["affine"]["ridge_lambda"]
            r, c = probes_np[f"probe__{dest}__matrix"], probes_np[f"probe__{dest}__bias"]
            z = responses[f"center_test_{source}"]
            original_pred = (train[f"{source}_test"] @ a+b) @ r+c
            np.testing.assert_allclose(np.mean((original_pred-truth)**2),
                                       metrics["transfer"][pair]["affine"]["semantic_mse"], atol=1e-10)
            for method, weights in WEIGHTS.items():
                m, bias, shift, iterations = fit(train[source+"_train"], train[dest+"_train"],
                    a, b, ridge, r, responses[f"train_{source}"], target, weights,
                    check=seed == 11 and source == "mlp" and dest == "cnn")
                transported = z @ m + bias
                j = responses[f"test_{source}"] @ m @ r
                finite = responses[f"finite_{source}"] @ m @ r
                # Independent tensor pullback via the full latent metric and the same two directions.
                v = responses[f"test_{source}"]
                np.testing.assert_allclose(gram(j), (v @ m @ (r @ r.T) @ m.T) @ v.swapaxes(1,2),
                                           rtol=1e-9, atol=1e-11)
                out = decoder[dest](torch.from_numpy(transported))
                cross = float((out-test_x).square().mean())
                gap = gram(j)-gram(saved[source+"_native"])
                row = dict(d=dim, seed=seed, source=source, destination=dest, method=method,
                           **score(j, finite, transported @ r + c, truth, target),
                           cross_mse=cross, ridge_loss_increase=shift, iterations=iterations,
                           source_tensor_gap=float(np.sqrt(np.mean(np.sum(gap**2, axis=(1,2)))) / np.linalg.norm(gram(target))))
                rows.append(row)
                saved[key+"__"+method+"__matrix"] = m
                saved[key+"__"+method+"__bias"] = bias
                if display and source == "mlp" and dest == "cnn":
                    add_method(dict(affine="Archived affine", tensor="Tensor adjustment",
                                    signed="Signed response", both="Combined adjustment")[method], j)
            if display and source == "mlp" and dest == "cnn":
                add_method("Native MLP", saved["mlp_native"])
                add_method("Native CNN", saved["cnn_native"])
        np.savez_compressed(folder / "maps.npz", **saved)
        print(group, "done", flush=True)
    for name, content in [("transfers", rows), ("native", native)]:
        with (OUT / (name+".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=content[0].keys())
            writer.writeheader()
            writer.writerows(content)
    assert len(rows) == 240 and len(native) == 30
    summary = dict(scipy=scipy.__version__, script=digest(Path(__file__)),
                   extraction=digest(OUT / "extraction.json"), weights=WEIGHTS, by_dim={})
    keys = ["tensor_error", "signed_error", "finite_error", "semantic_mse", "cross_mse",
            "angle_mae_deg", "source_tensor_gap", "ridge_loss_increase"]
    for dim in (8,32):
        at = [v for v in rows if v["d"]==dim]
        base = [v for v in at if v["method"]=="affine"]
        summary["by_dim"][dim] = {}
        for method in WEIGHTS:
            by = [v for v in at if v["method"]==method]
            assert len(by)==len(base)==30
            values = {k:float(np.mean([v[k] for v in by])) for k in keys}
            lower = {k:sum(r[k]<b[k] for r,b in zip(by,base)) for k in keys}
            summary["by_dim"][dim][method] = dict(mean=values, lower_than_affine=lower)
            print(dim,method, " ".join(f"{k}={v:.4g}({lower[k]})" for k,v in values.items()))
    template = (ROOT / "explorer_template.html").read_text(encoding="utf8")
    assert template.count("__ETTH1_DATA__")==1
    (ROOT / "explorer.html").write_text(template.replace("__ETTH1_DATA__", json.dumps(demo, allow_nan=False)), encoding="utf8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
