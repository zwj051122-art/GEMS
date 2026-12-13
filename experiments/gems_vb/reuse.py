"""Measure amortization over actual objective and RHS changes on retained LPs."""

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gems_v"))
from v1a import analyze, elapsed, reform
from observe import reference
from dataset import save
from lp import quality, read_mps, write_mps
from run_s1 import call


SERIES = (("network-n32-k4-s1709","network", "NET1", 4, "rhs"),
          ("inventory-t192-s7933","inventory", "R3_SC1", 1, "objective"),
          ("scenario-d32-s5-seed7933","scenario", "NA1", 5, "objective"))


def build_series(base, route, blocks, kind, length):
    detected, detection_ms = elapsed(analyze,base,route,blocks)
    initial, rewrite_ms = elapsed(reform,base,route,detected)
    initial_lp = initial[0]
    rng = np.random.default_rng(359)
    lp, variants, maps, costs, refs = [], [], [], [], []
    for count in range(length):
        if count == 0:
            new = base
        elif kind == "objective":
            new = replace(base,cost=base.cost+0.008*rng.normal(size=base.cost.size))
        else:
            factor = 1 - count/64
            new = replace(base,row_lo=base.row_lo*factor,row_hi=base.row_hi*factor)
        if count == 0:
            planned, mapping_ms = initial, 0.
        else:
            evidence = detected
            if route == "R3_SC1":
                evidence = replace(detected,model=replace(detected.model,cost=new.cost[detected.columns]))
            planned, mapping_ms = elapsed(reform,new,route,evidence)
        candidate, recover, _ = planned
        if (candidate.a != initial_lp.a).nnz or not np.array_equal(candidate.lo,initial_lp.lo) or not np.array_equal(candidate.hi,initial_lp.hi):
            raise ValueError("Update changed the retained numerical operator or variable bounds")
        lp.append(new)
        variants.append(candidate)
        maps.append(recover)
        costs.append(mapping_ms)
        refs.append(reference(new,"inventory" if route=="R3_SC1" else "other"))
    return (lp,variants,maps,costs,refs,detection_ms+rewrite_ms)


def run_series(args,directory,name,updated,originals,recovery,refs,rebuild_ms,base_prep,mode,repeat):
    mps = directory/f"{name}.mps"
    _,export_ms = elapsed(write_mps,updated[0],mps) if not mps.exists() else (None,0.)
    stream = directory/f"{name}.updates"
    if not stream.exists():
        with stream.open("wb") as file:
            np.asarray(updated[0].a.shape[::-1],dtype="<i4").tofile(file)
            for model in updated:
                for v in (model.cost,model.row_lo,model.row_hi):
                    np.asarray(v,dtype="<f8").tofile(file)
    for k in tuple(os.environ):
        if k.startswith("GEMS_"):
            os.environ.pop(k)
    os.environ["GEMS_VB_UPDATES"] = str(stream)
    setup, rows, steps, wall = call(args.probe,mps,"isolated",mode,0,len(updated),12.,directory/f"{name}-{repeat}")
    text = (directory/f"{name}-{repeat}.stderr").read_text()
    updates = [float(line.split(",")[2]) for line in text.splitlines() if line.startswith("GEMS_REUSE_UPDATE,")]
    if len(updates)!=len(updated):
        raise ValueError("Numerical update telemetry missing")
    for i,(row,raw,restore,ref,setup_ms,u_ms,step) in enumerate(zip(rows,originals,recovery,refs,rebuild_ms,updates,steps)):
        checked, recover_ms = elapsed(lambda: quality(raw,restore(row),ref))
        if not checked["passes"]:
            raise RuntimeError(f"Original reusable model failed verification {name}, step={i}")
        context = setup["init_ms"]+setup["parse_ms"] if i==0 else 0.
        oneoff = base_prep+export_ms if i==0 and name!="base" else 0.
        yield dict(route=name, session=repeat, call=i+1, updates_ms=u_ms, mapping_ms=setup_ms, setup_ms=oneoff,
                   context_parse_ms=context, api_ms=row["api_wall_ms"],verify_ms=recover_ms,
                   counted_ms=context+oneoff+row["api_wall_ms"]+recover_ms+u_ms+setup_ms,
                   native_session_wall_ms=wall, iterations=row["iterations"], init_route=step[1], **checked)


def main(args):
    args.output.mkdir(parents=True)
    results, amortized = [], []
    for case,family,route,blocks,kind in SERIES:
        directory = args.output/case
        directory.mkdir()
        base = read_mps(args.v1/case/"original.mps")
        lps,vars,maps,mapping,refs,prep=build_series(base,route,blocks,kind,args.calls)
        for repeat in range(3):
            comparison={}
            order=("base",route) if repeat%2==0 else (route,"base")
            for mode in order:
                alt=mode!= "base"
                current=vars if alt else lps
                # Write an independent MPS per session so cold export is measured every time.
                sample=directory/f"session-{repeat}"
                sample.mkdir(exist_ok=True)
                comparison[mode]=list(run_series(args,sample,mode,current,lps,maps if alt else [lambda r:r]*len(lps),
                    refs,mapping if alt else [0.]*len(lps),prep if alt else 0.,"D" if alt and route=="R3_SC1" else "A",repeat))
                results.extend(dict(case=case, family=family, update=kind,**r) for r in comparison[mode])
            cumulative=0.
            for i,(a,b) in enumerate(zip(comparison["base"],comparison[route]),1):
                delta=a["counted_ms"]-b["counted_ms"]
                cumulative+=delta
                amortized.append(dict(case=case,route=route,update=kind,session=repeat,invocations=i,
                                      saving_ms=delta,cumulative_saving_ms=cumulative))
        print(case,kind,"verified",flush=True)
    save(args.output/"updates.csv",results)
    save(args.output/"amortized.csv",amortized)
    summary=[]
    for case,_,route,_,kind in SERIES:
        rows=[r for r in amortized if r["case"]==case]
        gain=[median([r["saving_ms"] for r in rows if r["invocations"]==i]) for i in range(1,args.calls+1)]
        warm=median(gain[1:]); cumulative=np.cumsum(gain)
        first=next((i for i in range(1,args.calls+1) if cumulative[i-1]>0),None)
        steady=1 if gain[0]>0 else 2+math.floor(-gain[0]/warm) if warm>0 else None
        summary.append(dict(case=case,route=route,update=kind,cold_saving_ms=gain[0],median_warm_saving_ms=warm,
                            observed_first_positive=first,steady_state_break_even=steady,calls=args.calls,
                            cumulative_at_last_ms=float(cumulative[-1])))
    save(args.output/"summary.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("probe","v1","output"):
        parser.add_argument("--"+key,type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument("--calls",type=int,default=8)
    a=parser.parse_args()
    if not 2<=a.calls<=16:
        parser.error("--calls must be between 2 and 16")
    main(a)
