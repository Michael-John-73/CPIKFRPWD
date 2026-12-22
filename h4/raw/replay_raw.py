"""I extract H4 features and count fixed-key events from original photographs."""
from __future__ import annotations
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import traceback
from collections import defaultdict

HERE = Path(__file__).resolve().parent
SEAL = "26050db4855a2b8886218d255c70961c58a6e73271cca48bb6178c3c81bb1be4"
PIN = "e52ca870f7cc43fb95e2d5d00f7f94fd1fdef9b7dfc2d6c597fa3cfcb7e3b22b"
ROLES = {**{f"F{i:02d}_160":160 for i in range(32)}, "C":9000, "V1":30000, "V2":30000}
START = time.monotonic()
TOTAL = sum(ROLES.values())
DONE = INITIAL = 0
STAGE = "load"

def check(truth, detail):
    if not truth:
        raise RuntimeError(detail)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write(path, obj):
    temp=path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt==9:
                raise
            time.sleep(.15)

def report(msg, status="running", count=0):
    elapsed=time.monotonic()-START
    done=DONE+count
    eta=round(elapsed*(TOTAL-done)/(done-INITIAL),1) if done>INITIAL else None
    now=dt.datetime.now().astimezone().isoformat(timespec="seconds")
    state=dict(stage=STAGE,done=done,total=TOTAL,committed=DONE,elapsed_sec=round(elapsed,1),eta_sec=eta,status=status,message=msg,now=now,pid=os.getpid())
    write(HERE/"progress.json",state)
    width=min(20,20*done//TOTAL)
    bar="#"*width+"-"*(20-width)
    print(f"[ECHO] {now} [{bar}] | {done}/{TOTAL} | {100*done/TOTAL:.2f}% | elapsed {elapsed:.1f}s | ETA {eta}s | {STAGE} | {msg}",flush=True)
    with (HERE/"trace.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(state,ensure_ascii=False)+"\n")

def main():
    global DONE, INITIAL, STAGE, START, TOTAL
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=HERE.parents[1])
    parser.add_argument("--source",type=Path,help="directory containing the sl02 package")
    parser.add_argument("--inputs",type=Path,help="directory with frozen protocol.json, keys.npz and roster.jsonl")
    parser.add_argument("--data-root",type=Path,required=True,help="root containing iNaturalist/H4_candidates/original")
    parser.add_argument("--destination",type=Path,default=HERE/"replay",help="new or resumable result directory within raw/")
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--spot-check",action="store_true",help="Only F00-F02 and rows 0:512 of C, V1 and V2")
    parser.add_argument("--fit-only",action="store_true",help="Read fitting and calibration roles only")
    args=parser.parse_args()
    if args.spot_check and args.fit_only:
        parser.error("Choose --spot-check or --fit-only")
    plan=ROLES if not args.spot_check else {role:min(n,512) for role,n in ROLES.items() if role in ("F00_160","F01_160","F02_160","C","V1","V2")}
    if args.fit_only:
        plan={role:n for role,n in plan.items() if role not in ("V1","V2")}
    TOTAL=sum(plan.values())
    base=args.project_root.resolve()
    src=(args.source or HERE.parent/"inputs/snapshot/src").resolve()
    sys.path.insert(0,str(src))
    out=args.destination.resolve()
    check(out.is_relative_to(HERE) and out!=HERE,"destination must be a new subdirectory of raw")
    os.environ["TEMP"]=os.environ["TMP"]=str(HERE)
    for k,d in (("CUDA_CACHE_PATH","cuda_cache"),("TORCH_HOME","torch_home"),("MPLCONFIGDIR","mpl")):
        os.environ[k]=str(HERE/d)
    report("Pinned data and runtime verification")
    import numpy as np
    import PIL
    from sl02.followup_h4_h5 import gpu
    from sl02.followup_h4_h5.detector import FrozenDetector, StrictScorer, ImageItem, extract_rows
    from sl02.followup_h4_h5.scoring import score_chunk
    from sl02.followup_h4_h5.calibration import projection_ratios

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    protocol_path=(args.inputs or HERE.parent/"inputs")/"protocol.json"
    key_path=protocol_path.parent/"keys.npz"
    roster_path=(args.inputs or HERE.parent/"inputs")/"roster.jsonl"
    root=args.data_root.resolve()
    ref_path=HERE/"array_hashes.json"
    check(digest(ref_path.read_bytes())==SEAL,"wrong reference digest")
    ref=read(ref_path)
    check(digest(protocol_path.read_bytes())==PIN,"wrong protocol")
    check(digest(key_path.read_bytes())==ref["keys_sha256"],"wrong key panel")
    check(read(protocol_path)["active_hypotheses"]==["H4"],"H4 only")
    policy=ref["detector_policy"]
    physical=hashlib.sha256()
    rows=defaultdict(list)
    for line in roster_path.open(encoding="utf-8"):
        r=json.loads(line)
        physical.update(json.dumps([r[k] for k in ("role","role_ordinal","sample_id","shared_data_relpath","sha256","bytes")],separators=(',',':')).encode()+b"\n")
        rows[r["role"]].append(r)
    check(physical.hexdigest()==ref["physical_sha256"],"input order or identity differs")
    check({k:len(v) for k,v in rows.items()}==ROLES,"wrong role sizes")
    for v in rows.values():
        v.sort(key=lambda r:r["role_ordinal"])
    assets=dict(policy["detector"]["assets"])
    assets.update(official_repo=str(base/"vendor/ssl_watermarking"),encoder_path=str(base/"weights/dino_r50_plus.pth"),whitening_path=str(base/"weights/out2048_yfcc_orig.pth"))
    torch=gpu.require_cuda()
    torch.set_num_threads(2)
    env=gpu.environment()
    env["Pillow"]=PIL.__version__
    check(env["gpu"].endswith("RTX 5080") and not env["tf32_matmul"] and not env["tf32_cudnn"],"GPU or TF32 policy")
    report("Loading DINO weights on "+env["gpu"])
    detector=FrozenDetector(assets)
    with np.load(key_path,allow_pickle=False) as bundle:
        scorer=StrictScorer(bundle["keys_f32"],policy["angle"])
        keys64=torch.from_numpy(bundle["keys_f64"]).to("cuda")
    check(float(scorer.rho)==policy["rho_f32"],"wrong rho")
    modules={str(Path(m.__file__).relative_to(src)):digest(Path(m.__file__).read_bytes()) for n,m in list(sys.modules.items()) if n.startswith("sl02") and getattr(m,"__file__",None)}
    identity=dict(reference=SEAL,environment=env,detector=detector.load_report,modules=modules)
    for subdir in ("fit","continuous","bits","records"):
        (out/subdir).mkdir(parents=True,exist_ok=True)
    if (out/"identity.json").exists():
        check(read(out/"identity.json")==identity,"replay environment changed, choose a fresh destination")
    else:
        write(out/"identity.json",identity)
    parts=[]
    for role,n in plan.items():
        for start in range(0,n,512):
            end=min(n,start+512)
            name=role if role.startswith("F") else f"{role}_{start:06d}_{end:06d}"
            expected=ref["receipts"][name]
            receipt=out/"records"/(name+".json")
            if receipt.exists():
                old=read(receipt)
                check(old["seal"]==SEAL and old["reference"]==expected and old["rows"]==end-start,"stale receipt")
                for rel,h in old["archives"].items():
                    check(digest((out/rel).read_bytes())==h,"resume archive hash mismatch "+rel)
                parts.append(old)
                DONE+=end-start
    INITIAL=DONE
    START=time.monotonic()
    report("Resume scan complete")
    def group(i,total):
        report(f"Encoded {i}/{total} in chunk",count=i)
    for role,n in plan.items():
        STAGE=role
        for start in range(0,n,512):
            end=min(n,start+512)
            name=role if role.startswith("F") else f"{role}_{start:06d}_{end:06d}"
            receipt=out/"records"/(name+".json")
            if receipt.exists():
                continue
            if (HERE/"STOP").exists():
                report("Remove STOP and rerun to resume","paused")
                return
            items=[ImageItem(r["sample_id"],str(root/r["shared_data_relpath"]),r["sha256"],r["bytes"]) for r in rows[role][start:end]]
            ids=np.array([i.sample_id for i in items])
            options=dict(workers=args.workers,group=64,on_group=group)
            arrays={}
            observed={}
            if role.startswith("F"):
                features=extract_rows(detector,items,**options)
                arrays["fit"]=dict(features=features.cpu().numpy(),ids=ids)
            else:
                features,packed,boundary,ties=score_chunk(detector,scorer,items,**options)
                bits=packed.cpu().numpy()
                arrays["bits"]=dict(packed=bits,ids=ids)
                observed.update(packed_u8_sha256=digest(bits.tobytes()),boundary_pairs=int(boundary),ties=int(ties))
                if role=="C":
                    ratio=projection_ratios(features,keys64,policy["tau"]).cpu().numpy()
                    arrays["continuous"]=dict(ratio=ratio,ids=ids)
                    observed["ratio_f64le_sha256"]=digest(ratio.tobytes())
            observed["feature_f32le_sha256"]=digest(features.cpu().numpy().tobytes())
            expected=ref["receipts"][name]
            mismatch=sorted(k for k in set(expected)|set(observed) if expected.get(k)!=observed.get(k))
            archives={}
            for subdir,data in arrays.items():
                path=out/subdir/(name+".npz")
                temp=path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez(f,**data)
                os.replace(temp,path)
                archives[path.relative_to(out).as_posix()]=digest(path.read_bytes())
            record=dict(role=role,start=start,stop=end,rows=len(items),seal=SEAL,observed=observed,reference=expected,mismatch=mismatch,archives=archives)
            write(receipt,record)
            parts.append(record)
            DONE+=len(items)
            report(name+" "+("matched" if not mismatch else "DIFFERENCE "+str(mismatch)))
    STAGE="summary"
    check(DONE==TOTAL and len(parts)==sum((n+511)//512 for n in plan.values()),"incomplete replay")
    summary=dict(scope="spot" if args.spot_check else ("fit" if args.fit_only else "full"),roles=plan,verified_input_sha256=DONE,resumed_rows=INITIAL,chunks=len(parts),matches=sum(not r["mismatch"] for r in parts),differences=[r for r in parts if r["mismatch"]],matched_rows={k:sum(r['rows'] for r in parts if k in r["observed"] and k not in r['mismatch']) for k in ("feature_f32le_sha256","packed_u8_sha256","ratio_f64le_sha256")},environment=env)
    result_path=out/({"spot":"spot_result.json","fit":"fit_result.json","full":"result.json"}[summary["scope"]])
    write(result_path,summary)
    check(not summary["differences"],"differences in "+result_path.name)
    report(("Spot" if args.spot_check else "Full")+" H4 feature, calibration and detection checks matched","complete")

if __name__=="__main__":
    try:
        main()
    except BaseException as err:
        if isinstance(err,SystemExit) and err.code==0:
            raise
        report(str(err),"error")
        (HERE/"last_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
