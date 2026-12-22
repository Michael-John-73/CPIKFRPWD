"""Reproduce the prospective top-20 audit from the P66 supplement using NumPy."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def recount(packed, top):
    if packed.shape != (50_000, 24) or packed.dtype != np.uint8:
        raise ValueError("Expected 50,000 images and 192 packed event columns")
    counts = np.unpackbits(packed, axis=1, bitorder="big").sum(0, dtype=np.int64)
    excess = np.maximum(counts - 50, 0)
    results = {}
    for name in ("candidate", "G"):
        orders = top[name]
        if (len(orders) != 2 or any(len(set(r)) != len(r) or len(r) != 20
                                   or min(r) < 0 or max(r) >= 192 for r in orders)):
            raise ValueError("Malformed sealed top-20 lists")
        results[name] = [int(excess[order].sum()) for order in orders]
    net = sum(results["candidate"]) - sum(results["G"])
    return counts, results, net, Fraction(net, 2_000_000)


def main():
    for name, checksum in read(HERE/"manifest.json")["files_sha256"].items():
        with (HERE/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise ValueError(f"Supplement checksum differs: {name}")
    protocol = read(HERE/"protocol.json")
    verdict = read(HERE/"verdict.json")
    with np.load(HERE/"events.npz", allow_pickle=False) as data:
        counts, captured, net, delta = recount(data["packed"], protocol["top20"])
    if (counts.tolist() != verdict["counts"] or captured != verdict["H3"]["captured"]
            or net != verdict["H3"]["net_events"] or delta != Fraction(verdict["H3"]["gap_exact"])):
        raise ValueError("Stored verdict differs from recount")
    print(json.dumps(dict(captured=captured, net=net, gap=float(delta),
                          passes=delta > Fraction(protocol["decision_margin"]))))


if __name__ == "__main__":
    main()
