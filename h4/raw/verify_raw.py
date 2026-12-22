"""Read-only verification of H4 photo replay receipts and result arrays. No GPU or photos required."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE_SHA = "26050db4855a2b8886218d255c70961c58a6e73271cca48bb6178c3c81bb1be4"


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_chunk(directory, inputs, expected, name, role, start, stop):
    receipt = load(directory / "records" / (name + ".json"))
    require(receipt["seal"] == REFERENCE_SHA and receipt["role"] == role, name)
    require((receipt["start"], receipt["stop"], receipt["rows"]) == (start, stop, stop-start), name)
    require(receipt["observed"] == receipt["reference"] == expected and receipt["mismatch"] == [], name)
    outputs = {"fit": ("features", "<f4", 2048, "feature_f32le_sha256")} if role[0]=="F" else {
        "bits": ("packed", "u1", 24, "packed_u8_sha256")}
    if role == "C":
        outputs["continuous"] = ("ratio", "<f8", 192, "ratio_f64le_sha256")
    require(set(receipt["archives"]) == {f"{k}/{name}.npz" for k in outputs}, name)
    result = {}
    for folder, (key, dtype, cols, attr) in outputs.items():
        rel = f"{folder}/{name}.npz"
        path = directory / rel
        require(digest(path.read_bytes()) == receipt["archives"][rel], rel)
        with np.load(path, allow_pickle=False) as archive:
            a = archive[key]
            require(archive["ids"].tolist() == inputs, f"{name} image order")
            require(a.shape == (stop-start,cols) and a.dtype == np.dtype(dtype), rel)
            require(digest(a.tobytes()) == expected[attr], f"{name} array hash")
            if key == "packed":
                result["events"] = int(np.unpackbits(a, axis=1, bitorder="little").sum())
    return dict(name=name, role=role, start=start, stop=stop, rows=stop-start,
                boundary_pairs=expected.get("boundary_pairs"), ties=expected.get("ties"), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE.parent/"inputs")
    parser.add_argument("--destination", type=Path, default=HERE/"replay")
    parser.add_argument("--full", action="store_true", help="Expect all original chunks, not the six-chunk spot check")
    args = parser.parse_args()
    refs = HERE/"array_hashes.json"
    require(digest(refs.read_bytes()) == REFERENCE_SHA, "reference hash mismatch")
    ref = load(refs)
    require(digest((args.inputs/"keys.npz").read_bytes()) == ref["keys_sha256"], "panel differs")
    groups = defaultdict(list)
    physical = hashlib.sha256()
    fields = ("role","role_ordinal","sample_id","shared_data_relpath","sha256","bytes")
    for line in (args.inputs/"roster.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        physical.update(json.dumps([r[k] for k in fields],separators=(',',':')).encode()+b"\n")
        groups[r["role"]].append((r["role_ordinal"],r["sample_id"]))
    require(physical.hexdigest()==ref["physical_sha256"],"physical roster differs")
    path = args.destination / ("result.json" if args.full else "spot_result.json")
    summary = load(path)
    roles = {role:len(group) for role,group in groups.items()} if args.full else {
        "F00_160":160, "F01_160":160, "F02_160":160, "C":512, "V1":512, "V2":512}
    require(summary["roles"] == roles and not summary["differences"], "summary differs")
    checks = []
    for role, n in sorted(roles.items()):
        ids = [sample for _,sample in sorted(groups[role])]
        for start in range(0,n,512):
            stop = min(n,start+512)
            name = role if role[0]=="F" else f"{role}_{start:06d}_{stop:06d}"
            checks.append(check_chunk(args.destination,ids[start:stop],ref["receipts"][name],name,role,start,stop))
    require(len(checks) == (168 if args.full else 6) == summary["matches"], "chunk count")
    print(json.dumps(dict(scope=summary["scope"],feature_rows=sum(roles.values()),checked_chunks=len(checks),
                          calibration_pairs=roles["C"]*192,evaluation_pairs=(roles["V1"]+roles["V2"])*192,
                          event_counts={r:sum(t["events"] for t in checks if t["role"]==r) for r in ("C","V1","V2")},
                          result="PASS",chunks=checks),indent=2))


if __name__=="__main__":
    main()
