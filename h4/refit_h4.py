"""I refit the H4 priors and calibration, then recount the original evaluation panel."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
SRC = INPUT / "snapshot" / "src"
REFERENCE = HERE / "reference"
RULES = ("B","S0","S1","M0","M1","T0","T1","Tiso","Tshift")
sys.path.insert(0, str(SRC))
os.environ["TMP"] = os.environ["TEMP"] = str(HERE)
os.environ["CUDA_CACHE_PATH"] = str(HERE / "cuda_cache")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(s: str) -> None:
    print("[ECHO] " + s, flush=True)


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_inputs():
    for name, digest in {
        "protocol.json":"e52ca870f7cc43fb95e2d5d00f7f94fd1fdef9b7dfc2d6c597fa3cfcb7e3b22b",
        "roster.jsonl":"fb9083bda8d1511738eececff1b711af296d33057fbe6960d60cbde379c36cf9",
        "keys.npz":"4baaeafaf099d2289ddebc15204adafe8d9bbab1ebe58d787fdf2875e1cd0f7f",
    }.items():
        require(sha(INPUT / name) == digest, "Input digest failed: " + name)
    protocol = json.loads((INPUT / "protocol.json").read_text(encoding="utf8"))
    require(protocol["active_hypotheses"] == ["H4"], "Expected H4 only")
    rows = {}
    with (INPUT / "roster.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            rows.setdefault(row["role"], []).append(row)
    for part in rows.values():
        part.sort(key=lambda r: r["role_ordinal"])
        require([r["role_ordinal"] for r in part] == list(range(len(part))), "Role order mismatch")
    require(sha(HERE/"raw/array_hashes.json")=="26050db4855a2b8886218d255c70961c58a6e73271cca48bb6178c3c81bb1be4","Array signatures changed")
    ref = json.loads((HERE / "raw/array_hashes.json").read_text(encoding="utf8"))["receipts"]
    return protocol, rows, ref


def read_chunks(store: Path, rows, ref, role: str, folder: str) -> np.ndarray:
    field, dtype, width, signature = {
        "fit":("features","<f4",2048,"feature_f32le_sha256"),
        "continuous":("ratio","<f8",192,"ratio_f64le_sha256"),
        "bits":("packed","u1",24,"packed_u8_sha256")
    }[folder]
    chunks = []
    for start in range(0,len(rows[role]),512):
        end = min(start+512,len(rows[role]))
        name = role if folder=="fit" else f"{role}_{start:06d}_{end:06d}"
        with np.load(store / folder / (name+".npz"), allow_pickle=False) as part:
            data = part[field]
            if "key_ids" in part:
                require(np.array_equal(part["key_ids"],np.arange(192)),name+" key order")
            require(data.dtype == np.dtype(dtype) and data.shape == (end-start,width), name+" shape/type")
            require(part["ids" if "ids" in part else "row_ids"].tolist() == [r["sample_id"] for r in rows[role][start:end]], name+" order")
            require(hashlib.sha256(data.tobytes()).hexdigest() == ref[name][signature], name+" digest")
            chunks.append(data)
    return np.concatenate(chunks)


def fit(store: Path, target: Path, tile: int) -> None:
    import torch
    from sl02.followup_h4_h5 import calibration, author_variance, gpu, priors
    from sl02.review_h4 import methods
    gpu.require_cuda()
    torch.set_num_threads(2)
    torch.cuda.empty_cache()
    protocol, rows, ref = read_inputs()
    params = protocol["fit_spec"]
    spec = {"rank":8,"theta_bound":params["bingham"]["theta_bound"],
            "shape_bound":params["acg"]["shape_bound"],"ridge":params["bingham"]["ridge"],
            "tolerance":params["tail_tolerance_fpr"],
            "optimizer":{k:params["optimizer"][k] for k in ("maxiter","ftol","gtol")}}
    tau = protocol["detector_policy"]["tau"]
    penalty = protocol["calibration_spec"]["author_variance_penalty"]["lambda"]
    require(penalty==.016 and tuple(methods.NAMES)==RULES, "Method definition changed")
    with np.load(INPUT/"keys.npz",allow_pickle=False) as k:
        keys=torch.from_numpy(k["keys_f64"]).to("cuda")
    units=[]
    for i in range(32):
        arr=read_chunks(store,rows,ref,f"F{i:02d}_160","fit")
        f=torch.from_numpy(arr).to("cuda").double()
        units.append(f/torch.linalg.vector_norm(f,dim=1,keepdim=True))
    emit("32 fit blocks: 5120 features with original order and SHA-256")
    parts=[]
    for i in range(0,32,tile):
        block=priors.fit_h4_priors(torch.stack(units[i:i+tile]),keys,tau,spec)
        require(not any(block["hold_blocks"].values()), "Numerical HOLD in block group "+str(i))
        parts.append(torch.stack([block["bingham"]["p0"],block["acg"]["p0"]]))
        emit(f"Refitted and integrated {min(32,i+tile)}/32 blocks")
        del block
        torch.cuda.empty_cache()
    prior=torch.cat(parts,dim=1)
    z=read_chunks(store,rows,ref,"C","continuous")
    bits=read_chunks(store,rows,ref,"C","bits")
    ev=np.unpackbits(bits,axis=1,bitorder="little").astype(bool)
    folds=np.array([int(r["fold_id"]) for r in rows["C"]])
    authors=[r["author_group"] for r in rows["C"]]
    _,group=np.unique(authors,return_inverse=True)
    require(len(set(authors))==1081 and np.array_equal(ev,z>1), "Author or decision mismatch")
    events=torch.from_numpy(ev).to("cuda")
    ratios=torch.from_numpy(z).to("cuda")
    fold=torch.from_numpy(folds).to("cuda")
    calibrated=calibration.calibrate_h4(prior,ratios,events,fold,tau=tau)
    calibrated=author_variance.apply(calibrated,events,authors,penalty)
    require(not calibration.calibration_holds(calibrated,require_boundary_agreement=True),"Calibration HOLD")
    emit("Refitted original H4 calibration, now checking all nine rules")
    fitted=methods.fit(z,ev,group,folds,prior.cpu().numpy(),tau=tau,dimension=2048,penalty=penalty)
    data={"Q":calibrated["q"], "perm_cplus":calibrated["q_perm"], "weights":calibrated["weights"],
          "weights_perm":calibrated["weights_perm"], "p0":prior}
    # No original fitted values or outcomes are supplied to any of the optimizers.
    ref_path=REFERENCE / "predictions.npz"
    require(sha(ref_path)=="b83250285fd5d4d0d6e5902807b60eae458a27c16327b1d96f7f5fd7e6ab8e31","Sealed reference changed")
    checks={}
    with np.load(ref_path,allow_pickle=False) as original:
        for name,t in data.items():
            x=t.cpu().numpy()
            y=original[name]
            require(x.shape==y.shape and np.isfinite(x).all(),name+" shape or finiteness")
            checks[name]={"size":int(x.size),"exact":int((x==y).sum()),"max_abs":float(np.max(np.abs(x-y)))}
    primary=np.stack([data["Q"][:,0].cpu().numpy(),data["Q"][:,1].cpu().numpy(),
                      data["perm_cplus"].cpu().numpy()])
    q=fitted["q"]
    require(q.shape==(9,2,32,192) and np.isfinite(q).all(),"Unexpected forecast array")
    comparison=np.load(HERE/"q17/results/forecasts.npy",allow_pickle=False)
    report={"source":store.relative_to(HERE).as_posix(),
            "torch":torch.__version__,"device":torch.cuda.get_device_name(),"blocks_per_tile":tile,
            "registered":checks,"original_vs_component_solver_max_abs":float(np.max(np.abs(primary-q[[0,6,8]]))),
            "all_nine_max_abs":float(np.max(np.abs(q-comparison))),"all_nine_exact":int((q==comparison).sum()),
            "all_nine_n":int(q.size),"evaluation_used_for_fit":False,"penalty":penalty,
            "source_sha256":{Path(mod.__file__).relative_to(SRC).as_posix():sha(Path(mod.__file__))
                 for name,mod in sys.modules.items() if name.startswith("sl02") and getattr(mod,"__file__",None)}}
    np.save(target/"predictions.npy",q,allow_pickle=False)
    report["output_sha256"]=sha(target/"predictions.npy")
    save(target/"rebuild.json",report)
    emit(json.dumps(checks))
    require(report["all_nine_max_abs"]<=4e-12 and report["original_vs_component_solver_max_abs"]<=4e-12,
            "Inspect component forecast differences")
    require(max(checks[k]["max_abs"] for k in ("p0","Q","perm_cplus"))<=4e-12, "Inspect registered forecast differences")

def evaluate(store: Path, target: Path) -> None:
    """Only run this after refitting; reconstruct each evaluation count from little-endian bytes."""
    _, rows, ref=read_inputs()
    check=json.loads((target/"rebuild.json").read_text(encoding="utf8"))
    require(check["source"]==store.relative_to(HERE).as_posix() and
            check["output_sha256"]==sha(target/"predictions.npy"),"Refit source or forecast mismatch")
    q=np.load(target/"predictions.npy",allow_pickle=False)
    with (REFERENCE/"H4_independent_key_counts.csv").open(encoding="utf-8-sig",newline="") as f:
        counts=list(csv.DictReader(f))
    require([int(r["key_id"]) for r in counts]==list(range(192)), "Original key order")
    results=[]
    for role in ("V1","V2"):
        raw=read_chunks(store,rows,ref,role,"bits")
        bits=np.unpackbits(raw,axis=1,bitorder="little")
        c=bits.sum(axis=0,dtype=np.int64)
        require(bits.shape==(30000,192) and np.array_equal(c,[int(row[role+"_false_positives"]) for row in counts]),
                "Stored event count mismatch")
        for i,model in enumerate(("Bingham","ACG")):
            y=c/30000
            losses=((q[:,i]-y)**2).mean(axis=(1,2))
            d=dict(zip(RULES,losses.tolist()))
            gain=d["B"]-d["T1"]
            results.append({"view":role,"model":model,"events":int(c.sum()),"losses":d,
                            "gain":gain,"strict_pass":gain>1e-8})
            emit(f"{model}/{role} matches {int(c.sum())} events, gain {gain:.12g}")
    save(target/"recount.json",{"image_key_pairs":11520000,"key_counts_checked":384,"cells":results,
                               "all_four":all(r["strict_pass"] for r in results)})
    require(all(r["strict_pass"] for r in results),"Original H4 verdict did not reproduce")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("fit","evaluate","both"))
    parser.add_argument("--source",choices=("stored","raw"),default="stored")
    parser.add_argument("--tile",type=int,default=32,choices=(1,2,4,8,16,32))
    args=parser.parse_args()
    origin=HERE/("stored" if args.source=="stored" else "raw/replay")
    dest=HERE/("refit_"+args.source+("" if args.tile==32 else "_tile"+str(args.tile)))
    dest.mkdir(exist_ok=True)
    if args.command in ("fit","both"):
        fit(origin,dest,args.tile)
    if args.command in ("evaluate","both"):
        evaluate(origin,dest)
    emit("PASS")
