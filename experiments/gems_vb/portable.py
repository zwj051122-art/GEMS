"""Serve the structured forest on the solver host without ML dependencies."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import num


def features(row, mode):
    result = {n: np.log1p(num(row,n)) for n in ("model_rows", "model_cols", "model_nnz", "orig_nnz")}
    result.update(route=row["route"], backend=row["backend"], initializer=row["initializer"])
    if mode != "traditional":
        result.update({k: np.log1p(num(row,k)) for k in ("row_max_nnz","blocks","max_coupling_row_nnz")})
        result.update(family=row["family"], topology=row["topology"], row_reordered=int(row["row_reordered"]=="True"),
                      nnz_ratio=num(row,"model_nnz")/max(1.,num(row,"orig_nnz")))
    if mode == "spectral":
        result.update({k: np.log1p(float(v)) for k,v in row.items() if k.startswith(("unscaled_","norm_input_","before_pc_"))})
    return result


def freeze(bundle):
    model=bundle["model"]
    trees={}
    for key,estimator in model["models"].items():
        trees[key]=float(estimator) if isinstance(estimator,float) else [
            dict(left=t.tree_.children_left.tolist(),right=t.tree_.children_right.tolist(),
                 features=t.tree_.feature.tolist(),cut=t.tree_.threshold.tolist(),
                 value=t.tree_.value[:,0,0].tolist()) for t in estimator.estimators_]
    return dict(vocabulary=model["view"].vocabulary_,mode=model["mode"],trees=trees,interval_q=bundle["interval_q"])


def leaf(tree, inputs):
    node=0
    while tree["left"][node]>=0:
        node=(tree["left"] if inputs[tree["features"][node]]<=tree["cut"][node] else tree["right"])[node]
    return tree["value"][node]


def predict(bundle,row):
    vocab=bundle["vocabulary"]
    inputs=np.zeros(len(vocab),dtype=np.float32)
    for key,data in features(row,bundle["mode"]).items():
        if isinstance(data,str):
            key,data=f"{key}={data}",1.
        if key in vocab:
            inputs[vocab[key]]=data
    cost={}
    for key,forest in bundle["trees"].items():
        if isinstance(forest,float):
            value=forest
        else:
            value=sum(leaf(t,inputs) for t in forest)/len(forest)
            if not key.startswith(("iter_","time_")):
                value=np.expm1(value)
        cost[key]=float(max(value,0.))
    cost["total_ms"]=(num(row,"input_ms")+cost["preparation_ms"]+cost["initialization_ms"]+cost["recovery_ms"]
                      +cost["iterations"]*cost["iteration_ms"])
    return cost


if __name__ == "__main__":
    import joblib
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trained",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    frozen=freeze(joblib.load(args.trained))
    args.output.write_text(json.dumps(frozen,separators=(",",":")),encoding="utf-8")
