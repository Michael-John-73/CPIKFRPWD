"""Recalculate H4 contrasts and sensitivity from the unpacked, manifest-checked ZIP."""
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


MODELS, VIEWS = ("Bingham", "ACG"), ("V1", "V2")
BLOCKS, KEYS = 32, 192


def require(ok, message):
    if not ok:
        raise ValueError(message)


def binary_digest(values):
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()


def read_forecasts(root):
    def values(filename, prefix=""):
        lines = (root / filename).read_text(encoding="utf-8").splitlines()[1:]
        return np.array([float.fromhex(line.rsplit("\t", 1)[1]) for line in lines if line.startswith(prefix)], dtype=np.float64)

    return (values("forecast.hex.tsv").reshape(2, 2, BLOCKS, KEYS),
            values("forecast_aux.hex.tsv", "perm_cplus\t").reshape(2, BLOCKS, KEYS))


def block_losses(prediction, observed):
    return [sum((Fraction.from_float(float(q)) - y) ** 2 for q, y in zip(block, observed)) / KEYS for block in prediction]


def exact_contrasts(forecast, permuted, counts, sizes, ref):
    margin = Fraction(ref["margin"])
    expected = {(row["model"], row["view"]): row for row in ref["cells"]}
    results, by_block = {}, {}
    for m, model in enumerate(MODELS):
        for v, view in enumerate(VIEWS):
            observed = [Fraction(int(c), sizes[v]) for c in counts[v]]
            loss_b, loss_c, loss_perm = (block_losses(q, observed) for q in (forecast[m, 0], forecast[m, 1], permuted[m]))
            b, c, p = (sum(values) / BLOCKS for values in (loss_b, loss_c, loss_perm))
            delta = b - c
            values = {"mse_B": b, "mse_Cplus": c, "delta": delta, "margin_clearance": delta - margin,
                      "shortfall": max(Fraction(), margin - delta), "mse_permuted_Cplus": p,
                      "delta_permuted": b - p, "permuted_minus_Cplus": p - c}
            row = expected[(model, view)]
            require(all(values[k] == Fraction(x) for k, x in row["exact"].items()) and
                    (delta > margin) == row["passes_strict_margin"], f"Exact H4 contrasts disagree for {model}/{view}")
            results[f"{model}/{view}"] = {k: str(value) for k, value in values.items()}
            by_block[(model, view)] = [a - z for a, z in zip(loss_b, loss_c)]
    loo = ref["sensitivity"]["leave_one_block_out"]
    require([row["dropped_block"] for row in loo] == list(range(BLOCKS)), "Incomplete leave-one-block-out reference")
    for row in loo:
        dropped = row["dropped_block"]
        recomputed = []
        for atom in row["deltas"]:
            parts = by_block[(atom["model"], atom["view"])]
            value = (sum(parts) - parts[dropped]) / (BLOCKS - 1)
            require(value == Fraction(atom["delta"]) and (value > margin) == atom["clears"], f"Omitted block {dropped} disagrees")
            recomputed.append(value)
        require(len(recomputed) == 4 and all(x > margin for x in recomputed) == row["met"], "Omitted-block verdict disagrees")
    return results


def resample(groups, rng, indices):
    sizes, author_counts = groups
    width = sizes.numel()
    counter = indices[:, None] * width + torch.arange(width, dtype=torch.int64, device="cuda")
    draws = rng.integers(counter, width)
    multiplicities = torch.zeros(len(indices), width, dtype=torch.float64, device="cuda")
    multiplicities.scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float64))
    return multiplicities @ author_counts, multiplicities @ sizes


def sensitivity_replay(forecast, groups, root, ref):
    module = importlib.util.spec_from_file_location("h4_bootstrap_rng", root / "h4_bootstrap_rng.py")
    require(module is not None and module.loader is not None, "Cannot load packaged RNG")
    rng_source = importlib.util.module_from_spec(module)
    module.loader.exec_module(rng_source)
    design = ref["bootstrap_design"]
    streams = [rng_source.CounterRng(design["seed"], "sensitivity", "H4", view) for view in VIEWS]
    q = torch.from_numpy(forecast).to("cuda")
    qb, qc = q[:, 0], q[:, 1]
    intercept = (qb * qb - qc * qc).sum(dim=(1, 2))
    slopes = (qb - qc).sum(dim=1)
    sensitivity = ref["sensitivity"]
    expected = sensitivity["bootstrap"]
    pieces, digests = [], []
    for start in range(0, expected["replicates"], design["range_rows"]):
        stop = min(start + design["range_rows"], expected["replicates"])
        indices = torch.arange(start, stop, dtype=torch.int64, device="cuda")
        deltas, rows_drawn = [], []
        for group, stream in zip(groups, streams):
            counts, n = resample(group, stream, indices)
            total = torch.zeros(len(indices), len(MODELS), dtype=torch.float64, device="cuda")
            for k in range(KEYS):
                total = total + counts[:, k:k + 1] * slopes[:, k][None, :]
            deltas.append((intercept[None, :] - 2.0 * total / n[:, None]) / float(BLOCKS * KEYS))
            rows_drawn.append(n)
        delta = torch.stack(deltas, dim=2)
        minimum = delta.reshape(len(delta), -1).min(dim=1).values
        n_rep = torch.stack(rows_drawn, dim=1).round().to(torch.int64)
        arrays = {k: binary_digest(v.detach().cpu().numpy()) for k, v in (("delta", delta), ("min_delta", minimum), ("n_rep", n_rep))}
        message = {"kind": "H4", "start": start, "stop": stop, "arrays": arrays}
        digests.append(hashlib.sha256(json.dumps(message, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
        pieces.append(delta)
    require(digests == sensitivity["range_digests"], "Bootstrap replicate range digests disagree")
    samples = torch.cat(pieces).reshape(expected["replicates"], -1)
    min_delta = samples.min(dim=1).values
    levels = torch.tensor(expected["percentiles"], dtype=torch.float64, device="cuda")
    quantiles = torch.quantile(samples, levels, dim=0, interpolation="linear").T.tolist()
    names = [f"{m}/{v}" for m in MODELS for v in VIEWS]
    minimum = torch.quantile(min_delta, levels, interpolation="linear").tolist()
    share = float((min_delta > float(Fraction(ref["margin"]))).double().mean().item())
    require(dict(zip(names, quantiles)) == expected["delta_percentiles"] and minimum == expected["min_delta_percentiles"]
            and share == expected["fraction_min_delta_above_margin"], "Bootstrap summary disagrees")
    return {"draws": expected["replicates"], "range_digests": digests, "fraction_all_above_margin": share,
            "min_delta_percentiles": minimum, "delta_percentiles": dict(zip(names, quantiles))}


def replay(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ref = json.loads((root / "h4_reference.json").read_text(encoding="utf-8"))
    for name, member in manifest["members"].items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), f"Unsafe or missing member: {name}")
        blob = path.read_bytes()
        require(len(blob) == member["bytes"] and hashlib.sha256(blob).hexdigest() == member["sha256"], f"Package digest: {name}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    forecast, permuted = read_forecasts(root)
    counts, sizes, groups = [], [], []
    for view in VIEWS:
        events = np.fromfile(root / f"events_{view}.bin", dtype=np.uint8).reshape(-1, KEYS // 8)
        assert events.shape[0] == 30_000
        unpacked = np.unpackbits(events, axis=1, bitorder="little")
        by_key = unpacked.sum(axis=0, dtype=np.int64)
        require(binary_digest(by_key) == ref["counts_sha256"][view], f"Key counts disagree for {view}")
        authors = np.fromfile(root / f"authors_{view}.bin", dtype="<i4")
        require(len(authors) == len(events) and authors[0] == authors.min(), f"Invalid authors for {view}")
        idx = torch.from_numpy(authors.astype(np.int64) - int(authors.min())).to("cuda")
        group_sizes = torch.bincount(idx).double()
        require(bool((group_sizes > 0).all()), f"Non-dense author groups for {view}")
        totals = torch.zeros(len(group_sizes), KEYS, dtype=torch.float64, device="cuda")
        totals.index_add_(0, idx, torch.from_numpy(unpacked).to("cuda", dtype=torch.float64))
        counts.append(by_key)
        sizes.append(len(events))
        groups.append((group_sizes, totals))
    cells = exact_contrasts(forecast, permuted, counts, sizes, ref)
    bootstrap = sensitivity_replay(forecast, groups, root, ref)
    return {"status": "IDENTICAL", "run_id": ref["run_id"], "verdict_sha256": ref["verdict_sha256"],
            "sensitivity_sha256": ref["sensitivity_sha256"], "counts_sha256": ref["counts_sha256"], "exact_cells": cells,
            "leave_one_block_out_compared": BLOCKS, "bootstrap": bootstrap, "gpu": torch.cuda.get_device_name(0)}


if __name__ == "__main__":
    print(json.dumps(replay(Path(__file__).resolve().parent), sort_keys=True, allow_nan=False), flush=True)
