"""Execute one independently verified decision, with at most one capped trial."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import median
from subprocess import TimeoutExpired
from time import perf_counter

from dataset import num, read, save
from observe import fingerprint, original_metrics, products, reference
from portable import predict
from v1a import ROUTES, analyze, elapsed, reform
from lp import quality, read_mps, write_mps
from run_s1 import call
from runtime import highs_solve


def forecast_cpu(train, family, size):
    candidates = [r for r in train if r["family"]==family and r["passes"]=="True"]
    if not candidates or size > max(num(r,"nnz") for r in candidates):
        return None
    nearby = sorted(candidates,key=lambda r:abs(math.log1p(size)-math.log1p(num(r,"nnz"))))[:2]
    return median(sum(num(r,k) for k in ("cpu_ms","primal_recovery_ms","solution_verify_ms")) for r in nearby)


def setup_environment(backend, local_rows, pilot):
    for key in tuple(os.environ):
        if key.startswith("GEMS_"):
            os.environ.pop(key)
    if backend=="fused":
        os.environ.update(GEMS_B2_COORD="fused",GEMS_B2_LOCAL_ROWS=str(local_rows))
    if backend=="scan":
        os.environ["GEMS_R2_SCAN"]="1"
    if pilot:
        os.environ["GEMS_VB_ITERS"]="600"


def run_candidate(args, original, src, route, blocks, ref, path, pilot=False):
    start = perf_counter()
    library, backend, wanted = ROUTES[route]
    evidence = analyze(original,route,blocks)
    prepared = reform(original,route,evidence) if evidence is not None else None
    if prepared is None:
        return dict(route=route, passes=False, ms=(perf_counter()-start)*1000, result="mathematical_guard_rejected")
    model, restore, local_rows = prepared
    mps = path.with_suffix(".mps")
    if model is original:
        mps=src
    else:
        write_mps(model,mps)
    setup_environment(backend,local_rows,pilot)
    probe = (args.coupled_pilot if pilot else args.coupled_probe) if library=="coupled" else (args.pilot if pilot else args.probe)
    try:
        _,rows,steps,_ = call(probe,mps,"isolated",wanted or evidence,0,1,args.pilot_limit if pilot else 7.,path)
    finally:
        if pilot:
            os.environ.pop("GEMS_VB_ITERS",None)
    marker=f"GEMS_B2_COORD,fused,{local_rows}" if backend=="fused" else f"GEMS_R2,{backend},"
    if not any(s.startswith(marker) for s in path.with_suffix(".stderr").read_text().splitlines()):
        raise RuntimeError(f"Requested backend not used for {route}")
    raw=restore(rows[0])
    verify=quality(original,raw,ref)
    merit=original_metrics(original,raw["primal"],raw["dual"],ref,*products(original))["original_merit"] if raw["primal"] is not None else None
    return dict(route=route,iterations=rows[0]["iterations"],result=rows[0]["termination"],
                active_initializer=steps[0][1], merit=merit, ms=(perf_counter()-start)*1000,**verify)


def cpu(original, ref):
    start=perf_counter()
    raw=highs_solve(original,30.)
    checked=quality(original,raw,ref)
    return dict(route="cpu_original", result=raw["termination"], iterations=raw["iterations"],
                ms=(perf_counter()-start)*1000, **checked)


def attempt(args, original, src, route, blocks, ref, path, pilot=False):
    start = perf_counter()
    try:
        return run_candidate(args,original,src,route,blocks,ref,path,pilot)
    except (OSError, TimeoutExpired, RuntimeError, ValueError) as error:
        return dict(route=route, passes=False, result=type(error).__name__, detail=str(error),
                    ms=1000*(perf_counter()-start))


def plan(candidates,cpu_ms,policy,forced=None):
    ordered=sorted(candidates,key=lambda r:(-num(r,"lo_ms"),-num(r,"gain_ms"),r["route"]))
    base = min(num(r,"pred_base_total_ms")-num(r,"input_ms") for r in ordered)
    validated=[r for r in ordered if num(r,"lo_ms")>0]
    best=min([base]+[num(r,"pred_total_ms")-num(r,"input_ms") for r in validated])
    if policy=="auto" and cpu_ms is not None and cpu_ms<best:
        return None,"prefer_cpu"
    if forced:
        return next(r for r in ordered if r["route"]==forced),"trial_control"
    if validated:
        return validated[0],"positive_interval"
    possible=[r for r in ordered if num(r,"hi_ms")>0]
    if possible:
        promising=max(possible,key=lambda r:num(r,"gain_ms"))
        pilot_cost=num(promising,"pred_initialization_ms")+num(promising,"pred_preparation_ms")
        if num(promising,"hi_ms")>pilot_cost and num(promising,"pred_time_600")>=.4:
            return promising,"budgeted_trial"
        return None,"trial_cost_exceeds_upside"
    return None,"nonpositive_interval"


def execute(args, rows, descriptors, bundle, policy, directory, train, forced=None, cold_floor=None):
    directory.mkdir(parents=True)
    case=rows[0]["case"]
    src=args.v1/case/"original.mps"
    original,parse=elapsed(read_mps,src)
    # All forecast rows come from the same registered original problem.
    ids={r["original_group"] for r in rows}
    if len(ids)!=1 or any(r["split"]!="holdout" for r in rows):
        raise ValueError("Only a grouped holdout candidate menu is accepted")
    input_sha=fingerprint(src)
    if any(r["input_sha256"]!=input_sha for r in rows):
        raise ValueError("Forecast menu does not belong to the actual input MPS")
    ref=reference(original,rows[0]["family"])
    start=perf_counter()
    predicted_cpu=forecast_cpu(train,rows[0]["family"],original.a.nnz)
    prefix=perf_counter()
    # Use only the structural descriptor fields. Measured holdout outcomes are
    # present in the evidence CSV but are never consumed by predict or plan.
    if policy=="early_cpu" and predicted_cpu is not None and 2*predicted_cpu<cold_floor:
        score_ms=0.
        candidate,reason=None,"cpu_before_scoring"
    else:
        forecasts={name:predict(bundle,desc) for name,desc in descriptors.items()}
        scored=[]
        for previous in rows:
            actual=forecasts[previous["route"]]
            control=forecasts[previous["baseline_route"]]
            predicted=control["total_ms"]-actual["total_ms"]
            if abs(predicted-num(previous,"gain_ms"))>1e-3:
                raise ValueError("Serving forecast differs from the independently evaluated forest")
            width=bundle["interval_q"]*max(30.,.15*control["total_ms"])
            scored.append(dict(previous,gain_ms=predicted,lo_ms=predicted-width,hi_ms=predicted+width,
                               pred_base_total_ms=control["total_ms"],**{"pred_"+k:v for k,v in actual.items()}))
        score_ms=(perf_counter()-prefix)*1000
        candidate,reason=plan(scored,predicted_cpu,"auto" if policy=="early_cpu" else policy,forced)
    plan_ms=(perf_counter()-start)*1000
    blocks=int(num(rows[0],"blocks"))
    attempts=[]
    trial=False
    if reason in ("prefer_cpu","cpu_before_scoring"):
        attempts.append(cpu(original,ref))
    elif reason in ("trial_control","budgeted_trial"):
        trial=True
        route=candidate["route"]
        pilot=attempt(args,original,src,route,blocks,ref,directory/"pilot",pilot=True)
        attempts.append(pilot)
        if not pilot["passes"]:
            if (pilot.get("merit") is not None and pilot["merit"]<=1e-3 and pilot.get("iterations",0)>0
                    and pilot["ms"]<num(candidate,"hi_ms")):
                attempts.append(attempt(args,original,src,route,blocks,ref,directory/"selected"))
                reason+="_continue"
            else:
                reason+="_retain_original"
    elif candidate:
        attempts.append(attempt(args,original,src,candidate["route"],blocks,ref,directory/"selected"))
    if not any(r["passes"] for r in attempts):
        attempts.append(attempt(args,original,src,"base",blocks,ref,directory/"original"))
        if not attempts[-1]["passes"]:
            attempts.append(cpu(original,ref))
    selected=next((r for r in reversed(attempts) if r["passes"]),None)
    if selected is None:
        raise RuntimeError(f"Original LP did not pass after fallback: {case}")
    cost=sum(r["ms"] for r in attempts)+plan_ms+parse
    output=dict(case=case,family=rows[0]["family"],policy=policy,source_sha256=input_sha,control=forced,
                reason=reason,trial=trial,tries=len(attempts),chosen=selected["route"],pass_verified=selected["passes"],
                proposed=candidate["route"] if candidate else None,predicted_cpu_ms=predicted_cpu,
                cold_context_floor_ms=cold_floor,
                gain_lo_ms=num(candidate,"lo_ms") if candidate else None,gain_hi_ms=num(candidate,"hi_ms") if candidate else None,
                total_ms=cost,parse_ms=parse,plan_ms=plan_ms,model_score_ms=score_ms, attempts=attempts)
    (directory/"decision.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    del output["attempts"]
    return output


def main(args):
    args.output.mkdir(parents=True)
    menus=defaultdict(list)
    for row in read(args.predictions):
        if row["family"]!="coupling":
            menus[row["case"]].append(row)
    descriptors=defaultdict(dict)
    for row in read(args.data):
        if row["case"] in menus:
            descriptors[row["case"]][row["route"]]=row
    bundle=json.loads(args.bundle.read_text(encoding="utf-8"))
    training=[r for r in read(args.cpu) if r["split"]=="train"]
    results=[]
    if args.early_cpu_history:
        startup=sorted(num(r,"context_ms") for r in read(args.early_cpu_history) if (
                       r["split"]=="train" and r["session"]=="cold" and r["route"]=="base"))
        if not startup:
            raise ValueError("Cannot calibrate CPU gate without training startup measurements")
        cold_floor=startup[len(startup)//10]
        for name,rows in menus.items():
            results.append(execute(args,rows,descriptors[name],bundle,"early_cpu",args.output/name/"early_cpu",
                                   training,cold_floor=cold_floor))
        save(args.output/"decisions.csv",results)
        return
    for name,rows in menus.items():
        for policy in ("auto","gpu"):
            results.append(execute(args,rows,descriptors[name],bundle,policy,args.output/name/policy,training))
        print(name,results[-2]["chosen"],results[-1]["chosen"],flush=True)
    controls=(("scenario-d32-s5-seed7933","NA1"),("network-n32-k4-s7933","NET1"),
              ("inventory-t192-s7933","R3_SC1"))
    for case,route in controls:
        results.append(execute(args,menus[case],descriptors[case],bundle,"gpu",args.output/case/"trial_control",training,forced=route))
    save(args.output/"decisions.csv",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("probe","coupled-probe","pilot","coupled-pilot","predictions","data","bundle","cpu","v1","output"):
        parser.add_argument("--"+key,type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument("--pilot-limit",type=float,default=.35)
    parser.add_argument("--early-cpu-history",type=Path,help="Run the cold-start bypass ablation on the same holdout")
    main(parser.parse_args())
