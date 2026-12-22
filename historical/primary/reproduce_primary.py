"""Rebuild the five PAPER9 verdicts from the supplementary event arrays."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = 192
K = 20
COV_MARGIN = Fraction(1, 100_000_000)
AUDIT_MARGIN = Fraction(1, 20_000)
COMPARATORS = ("B0", "B2", "Gcal", "ACG")
METHODS = ("M", "G", "G240", "B2", "COCO", "random_expectation")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest():
    manifest_path = HERE / "manifest.json"
    require(sha(manifest_path) == (HERE / "manifest.sha256").read_text().strip(), "Manifest hash mismatch")
    manifest = read(manifest_path)
    require(manifest["schema"] == "paper9-primary-reproducibility-v1", "Unexpected package schema")
    for name, digest in manifest["files_sha256"].items():
        path = (HERE / name).resolve()
        require(path.is_relative_to(HERE) and sha(path) == digest, f"Input changed: {name}")
    return manifest


def json_out(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_out(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def covariance(a, b, na, nb):
    j = len(a)
    return Fraction(j * sum(x*y for x,y in zip(a,b,strict=True)) - sum(a)*sum(b), j*j*na*nb)


def loss_gaps(artifact, prefix, p):
    def loss(q):
        errors = ((Fraction.from_float(float(q[r,j])) - p[j])**2
                  for r in range(2) for j in range(KEYS))
        return sum(errors)/(2*KEYS)
    base = loss(artifact[prefix+"M"])
    return {name: loss(artifact[prefix+name])-base for name in COMPARATORS}


def top_scores(events, keys):
    excess_hits = [max(x-50,0) for x in events]
    return sum(excess_hits[j] for j in keys[:K]), sum(events[j] > 50 for j in keys[:K])


def load_bits():
    with np.load(HERE/"data/primary_bits.npz", allow_pickle=False) as archive:
        maps = {}
        ids = {role:archive[f"{role}_ids"].tolist() for role in ("A","B","X")}
        halves = archive["X_halves"].tolist()
        for label in ("old_A","old_B","fresh_A","fresh_B","external_X"):
            src = archive[label]
            require(src.dtype==np.uint8 and src.shape==(50_000,KEYS//8), f"Unexpected shape for {label}")
            maps[label] = np.unpackbits(src,axis=1,count=KEYS,bitorder="big")
    with (HERE/"data/rosters.csv").open(encoding="utf-8",newline="") as stream:
        readers = {role:[] for role in ids}
        for row in csv.DictReader(stream):
            readers[row["roster"]].append(row)
    require(len(set(ids["A"] + ids["B"] + ids["X"]))==150_000, "Roster overlap or repeated identifier")
    for role, rows in readers.items():
        require([row["image_id"] for row in rows]==ids[role]
                and [int(row["row"]) for row in rows]==list(range(1,50_001)), f"Row IDs changed: {role}")
    authors = {}
    require([row["half"] for row in readers["X"]] == halves and Counter(halves)=={"X1":25_000,"X2":25_000}
            and all(authors.setdefault(row["photographer_group"],row["half"])==row["half"] for row in readers["X"]),
            "Invalid external half or mixed author profile")
    return maps,np.array(halves)


def run_primary(maps, halves, output):
    counts = {name:array.sum(axis=0,dtype=np.int64).tolist() for name,array in maps.items()}
    original_a, original_b = counts["old_A"], counts["old_B"]
    pooled = [a+b for a,b in zip(original_a,original_b,strict=True)]
    x = counts["external_X"]
    x1 = maps["external_X"][halves=="X1"].sum(axis=0,dtype=np.int64)
    x2 = maps["external_X"][halves=="X2"].sum(axis=0,dtype=np.int64)
    require((x1+x2).tolist()==x, "X1 and X2 fail the exact partition check")
    p_original = [Fraction(q,100_000) for q in pooled]
    p_fresh = [Fraction(a+b,100_000) for a,b in zip(counts["fresh_A"],counts["fresh_B"],strict=True)]
    rank = read(HERE/"data/orders.json")
    with np.load(HERE/"data/forecasts.npz",allow_pickle=False) as npz:
        forecasts = {k:npz[k] for k in npz.files}
    for panel in ("old","fresh"):
        require(forecasts[panel+"_keys"].shape==(KEYS,2048)
                and np.array_equal(forecasts[panel+"_key_ids"],np.arange(KEYS)), f"Malformed key panel: {panel}")
        for method in (*COMPARATORS,"M"):
            values = forecasts[panel+"_"+method]
            require(values.shape==(2,KEYS) and np.isfinite(values).all() and ((0<=values)&(values<=1)).all(),
                    f"Malformed forecast: {panel} {method}")
    for fit, order in enumerate(rank):
        for m, indices in order.items():
            values = forecasts["old_"+m][fit]
            require(indices==sorted(range(KEYS),key=lambda j:(-values[j],j)), f"Sealed order mismatch: {fit} {m}")
        require(order["M"]==order["ACG"]==order["projection"], "Selected directions have divergent orders")

    gap = loss_gaps(forecasts,"old_",p_original)
    gap_fresh = loss_gaps(forecasts,"fresh_",p_fresh)
    h1 = covariance(original_a,original_b,50_000,50_000)
    h1x = covariance(pooled,x,100_000,50_000)
    excess = [(top_scores(x,fit["M"])[0],top_scores(x,fit["G"])[0]) for fit in rank]
    h3 = Fraction(sum(m-g for m,g in excess),2*K*50_000)
    result = {"H1":h1>COV_MARGIN, "H2":all(v>COV_MARGIN for v in gap.values()),
              "H2-R": all((v>COV_MARGIN if m=="Gcal" else abs(v)<COV_MARGIN) for m,v in gap_fresh.items()),
              "H1-X":h1x>COV_MARGIN, "H3":h3>AUDIT_MARGIN}
    expected = read(HERE/"evidence/primary_expected.json")
    require(result==expected["verdicts"], "Primary outcome differs from the sealed reference")
    for name,value in (("H1",h1),("H1-X",h1x),("H3",h3)):
        require(value==Fraction(expected["exact_effects"][name]), f"Exact {name} estimate differs")
    require(all(v==Fraction(expected["H2_exact_gaps"][m]) for m,v in gap.items()), "Original loss contrasts differ")
    require(all(math.isclose(float(v),expected["H2R_gaps"][m],rel_tol=1e-12,abs_tol=1e-20)
                for m,v in gap_fresh.items()), "Fresh-key loss contrasts differ")

    audit = []
    for method in METHODS:
        pairs = ([top_scores(x,fit[method]) for fit in rank] if method!="random_expectation"
                 else [(Fraction(K*sum(max(v-50,0) for v in x),KEYS),
                        Fraction(K*sum(v>50 for v in x),KEYS))]*2)
        audit.append(dict(method=method,excess_fit0=float(pairs[0][0]),excess_fit1=float(pairs[1][0]),
                          mean_excess=float((pairs[0][0]+pairs[1][0])/2),
                          keys_fit0=float(pairs[0][1]),keys_fit1=float(pairs[1][1])))
    overlap = []
    for multiplier in (2,3):
        a = {i for i,n in enumerate(pooled) if 2000*n>multiplier*100_000}
        b = {i for i,n in enumerate(x) if 2000*n>multiplier*50_000}
        overlap.append(dict(cutoff=float(Fraction(multiplier,2000)),pooled_COCO=len(a),external_X=len(b),both=len(a&b)))
    csv_out(output/"audit_controls.csv",audit)
    csv_out(output/"overlap.csv",overlap)
    csv_out(output/"per_key_counts.csv",[
        dict(key=j,original_A=original_a[j],original_B=original_b[j],
             fresh_A=counts["fresh_A"][j],fresh_B=counts["fresh_B"][j],X=x[j],X1=int(x1[j]),X2=int(x2[j]))
        for j in range(KEYS)
    ])
    json_out(output/"verdicts.json",dict(verdicts=result, H1=str(h1), H1_X=str(h1x), H3=str(h3),
                                        H2_gaps={m:str(v) for m,v in gap.items()},
                                        H2R_gaps={m:str(v) for m,v in gap_fresh.items()}))
    print("[ECHO] All five frozen verdicts, point estimates, audit controls and overlap counts reproduced.",flush=True)
    return rank


def run_sizing(maps, rank, output):
    sys.path.insert(0,str(HERE/"frozen_source"))
    from plan_external_precision import donor_classes, scaled_numerators
    from refine_external_precision import simulate
    from scipy.stats import binom

    reference = read(HERE/"evidence/planning_refined.json")
    n_grid = reference["n_grid"]
    reps = reference["replicates_per_scenario"]
    mc_order = int(binom.ppf(1-.01/(len(n_grid)*4*2),reps,.95))+1
    require(mc_order==reference["mc_bound"]["upper_order_statistic_1based"], "Monte Carlo index differs")
    top_weights = np.zeros(KEYS,dtype=np.int64)
    for fit in rank:
        top_weights[fit["M"][:K]] += 1
        top_weights[fit["G"][:K]] -= 1
    donors = {letter: maps["old_"+letter.upper()] for letter in ("a","b")}
    anchor = sum(bits.sum(0,dtype=np.int64) for bits in donors.values())
    weight = KEYS*anchor - anchor.sum()
    scale = np.array([100_000*KEYS**2,2*K*1000],dtype=np.float64)
    by_scenario = {(s["donor"],s["cluster_size"],s["N"]):s for s in reference["scenarios"]}
    simulated = []
    start = monotonic()
    for donor_index,(letter,bits) in enumerate(donors.items()):
        candidates, freq = donor_classes(bits)
        target = scaled_numerators(bits.sum(0,dtype=np.int64),len(bits),weight,top_weights)[0]
        for cluster in (1,2):
            for n in n_grid:
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                    [reference["base_seed"],donor_index,cluster,n])))
                observed = simulate(candidates,freq,n//cluster,rng,weight,top_weights,target,scale,reps,mc_order)
                item = dict(donor=letter,cluster_size=cluster,N=n,**observed)
                require(item==by_scenario[letter,cluster,n], f"Stored Monte Carlo scenario differs: {letter}, {cluster}, {n}")
                simulated.append(item)
                elapsed = monotonic()-start
                eta = round(elapsed*(24-len(simulated))/len(simulated))
                print(f"[ECHO] Sizing {len(simulated)}/24 | COCO {letter.upper()} | n={n} | group={cluster} | "
                      f"elapsed={elapsed:.1f}s | ETA={eta}s",flush=True)
    grid = []
    tolerances = reference["tolerances"]
    for n in n_grid:
        worst = {k:max(s[k]["q95_mc_upper"] for s in simulated if s["N"]==n) for k in tolerances}
        grid.append(dict(N=n,worst_mc_upper=worst,passed=all(x<=tolerances[name] for name,x in worst.items())))
    chosen = next((r["N"] for r in grid if r["passed"]),None)
    require(grid==reference["grid_summary"] and chosen==reference["selected_N_per_external_roster"]==50_000,
            "External sample-size decision differs")
    json_out(output/"sizing_results.json",dict(scenarios=simulated,grid_summary=grid,selected_N=chosen))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sizing",action="store_true",help="Run all 24 Monte Carlo scenarios, in addition to the five verdicts.")
    cli.add_argument("--output",type=Path,default=HERE/"results")
    args = cli.parse_args()
    verify_manifest()
    print("[ECHO] Archive checksums verified.",flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    data, halves = load_bits()
    rank = run_primary(data,halves,args.output)
    if args.sizing:
        run_sizing(data,rank,args.output)
    print("PAPER9_REPRODUCED",flush=True)


if __name__=="__main__":
    main()
