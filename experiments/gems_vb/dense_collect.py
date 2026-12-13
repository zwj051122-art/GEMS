"""Validate per-iteration proximal snapshots against unchanged solver checkpoints."""

import argparse
from pathlib import Path

import numpy as np

from observe import (Collector, analyze, fingerprint, load_checkpoints, original_metrics,
                     products, read_mps, reference, reform, write_mps)
from dataset import save


def main(args):
    collector=Collector(args)
    case="scenario-d32-s5-seed7933"
    source=args.v1/case/"original.mps"
    base=read_mps(source)
    merged,recover,_=reform(base,"NA1",analyze(base,"NA1",5))
    candidate=collector.out/"merged.mps"
    write_mps(merged,candidate)
    ref=reference(base,"scenario")
    direct,transpose=products(base)
    rows,summary=[],[]
    for route,model,path,restore,want in (("base",base,source,lambda r:r,1600),("NA1",merged,candidate,recover,13000)):
        result,_=collector.run(case,"dense",7933,"counterexample","scenario",base,fingerprint(source),route,model,path,
                               restore,ref,initializer="C",dense=True)
        if result["iterations"]!=want or not result["passes"] or result["evaluation_interval"]!=200:
            raise RuntimeError(f"Dense capture changed the trajectory endpoint: {route} {result['iterations']}")
        directory=collector.out/result["run_id"]
        checkpoints,col,row,bs,os=load_checkpoints(directory/"trace.bin")
        n,m=len(col),len(row)
        _, adjoint=products(model)
        threshold=None
        with (directory/"dense.bin").open("rb") as stream:
            for window in range(want//200):
                x=np.fromfile(stream,"<f8",n*200).reshape(200,n)
                y=np.fromfile(stream,"<f8",m*200).reshape(200,m)
                a=checkpoints[window+1]
                if not np.array_equal(x[-1],a["x"]) or not np.array_equal(y[-1],a["y"]):
                    raise RuntimeError(f"Dense and ordinary checkpoint differ at {route}/{window}")
                for i,(px,py) in enumerate(zip(x,y),1):
                    it=window*200+i
                    z=px/col/bs; dual=py/row/os
                    raw=restore(dict(primal=z,dual=dual,reduced_cost=model.cost-adjoint(dual)))
                    metric=original_metrics(base,raw["primal"],raw["dual"],ref,direct,transpose)
                    if threshold is None and metric["original_merit"]<=1e-6:
                        threshold=it
                    rows.append(dict(case=case,route=route,iteration=it,**metric))
            if stream.read(1):
                raise ValueError(f"Unexpected trailing dense bytes: {route}")
        summary.append(dict(route=route,iterations=want,first_original_1e6=threshold,checkpoints_bitwise_equal=want//200))
        print(route,want,threshold,flush=True)
    save(collector.out/"dense_curves.csv",rows)
    save(collector.out/"dense_summary.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("probe","coupled-probe","v1","output"):
        parser.add_argument("--"+key,type=lambda p:Path(p).resolve(),required=True)
    main(parser.parse_args())
