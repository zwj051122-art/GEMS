"""Grouped stage-wise predictors, event probabilities and calibrated net-gain intervals."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from dataset import read, save, num
from portable import features


PHASES = ("preparation_ms", "initialization_ms", "iterations", "iteration_ms", "recovery_ms")
ITER = (400, 2000, 8000)
TIME = (600, 1200)
EVENTS = tuple(f"iter_{b}" for b in ITER) + tuple(f"time_{b}" for b in TIME)
METHODS = ("rules", "linear", "random_forest", "xgboost")
FEATURE_SETS = ("traditional", "structure", "spectral")
PRIMARY = ("random_forest", "structure")


def event(row, key):
    kind, bound = key.split("_")
    metric = num(row,"iterations" if kind=="iter" else "total_ms")
    target = int(bound)
    if row["verified"]=="True":
        return float(metric <= target)
    # An unresolved run proves only that the threshold has not been met up
    # to its observed budget. A shorter censor supplies no binary label.
    return 0. if metric >= target else np.nan


def estimator(name):
    if name == "linear":
        # Inputs are already log-scaled by physical quantity. Unit-variance
        # scaling would amplify FP64 noise in constant spectral certificates.
        return Ridge(alpha=5.)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=36, max_depth=7, min_samples_leaf=3, random_state=79, n_jobs=2)
    return XGBRegressor(n_estimators=48, max_depth=3, learning_rate=.07, min_child_weight=3,
                        reg_lambda=2, n_jobs=2, random_state=79, objective="reg:squarederror")


def fit(rows, method, mode):
    view = DictVectorizer(sparse=False)
    x = view.fit_transform([features(r,mode) for r in rows])
    models = {}
    for key in (*PHASES,*EVENTS):
        y = np.asarray([event(r,key) if key in EVENTS else num(r,key) if (
            r["verified"]=="True" or key in ("preparation_ms","initialization_ms","recovery_ms")) else np.nan for r in rows])
        observed = np.isfinite(y)
        active = y[observed]
        if not len(active):
            raise ValueError(f"No observed training response {key}")
        if method == "rules":
            models[key] = {"values":active, "x":x[observed],
                           "routes":np.asarray([r["route"] for r in rows])[observed]}
        elif np.ptp(active)==0:
            models[key] = float(active[0])
        else:
            model = estimator(method)
            model.fit(x[observed],active if key in EVENTS else np.log1p(active))
            models[key] = model
    return dict(view=view,mode=mode,method=method,models=models, scale=np.maximum(x.std(axis=0),.2))


def predictions(model, rows):
    start = perf_counter()
    x = model["view"].transform([features(r,model["mode"]) for r in rows])
    forecasts = {}
    for key, learner in model["models"].items():
        if model["method"] == "rules":
            d = np.abs((x[:,None,:]-learner["x"][None,:,:])/model["scale"]).mean(axis=2)
            d += .8*(np.asarray([r["route"] for r in rows])[:,None] != learner["routes"][None,:])
            indices = np.argsort(d,axis=1,kind="stable")[:,:5]
            pred = np.median(learner["values"][indices], axis=1)
        elif isinstance(learner,float):
            pred = np.full(len(rows),learner)
        else:
            pred = learner.predict(x)
            if key not in EVENTS:
                pred = np.expm1(pred)
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite forecast for {model['method']} {key}")
        forecasts[key] = np.clip(pred,0,1) if key in EVENTS else np.maximum(pred,0.)
    for sequence in (EVENTS[:len(ITER)],EVENTS[len(ITER):]):
        for left,right in zip(sequence,sequence[1:]):
            forecasts[right] = np.maximum(forecasts[left],forecasts[right])
    cost = (np.asarray([num(r,"input_ms") for r in rows]) + forecasts["preparation_ms"] + forecasts["initialization_ms"]
            + forecasts["iterations"]*forecasts["iteration_ms"]+forecasts["recovery_ms"])
    forecast_ms = 1000*(perf_counter()-start)/max(1,len(rows))
    return [dict(**r, **{f"pred_{k}":float(v[i]) for k,v in forecasts.items()}, pred_total_ms=float(cost[i]),
                 prediction_ms=forecast_ms) for i,r in enumerate(rows)]


def paired(rows, quantile=None):
    index = {(r["case"],r["route"]):r for r in rows}
    for row in rows:
        if row["route"] in ("base","coupled_base"):
            continue
        base = index[row["case"],row["baseline_route"]]
        value = base["pred_total_ms"]-row["pred_total_ms"]
        scale = max(30.,.15*base["pred_total_ms"])
        observed = num(base,"total_ms")-num(row,"total_ms") if base["verified"]==row["verified"]=="True" else None
        yield dict(**row, observed_gain_ms=observed, gain_ms=value, interval_scale=scale,
                   lo_ms=value-quantile*scale if quantile is not None else None,
                   hi_ms=value+quantile*scale if quantile is not None else None,
                   pred_base_total_ms=base["pred_total_ms"], actual_base_total_ms=num(base,"total_ms"),
                   base_verified=base["verified"])


def conformal(pairs, level=.8):
    groups = defaultdict(list)
    for p in pairs:
        if p["observed_gain_ms"] is not None:
            groups[p["original_group"]].append(abs(p["observed_gain_ms"]-p["gain_ms"])/p["interval_scale"])
    scores = sorted(max(a) for a in groups.values())
    rank = math.ceil((len(scores)+1)*level)
    if rank > len(scores):
        raise ValueError("Too few group-calibration scores for a finite interval")
    return scores[rank-1],len(scores)


def semantic_family(row):
    return "inventory" if row["family"]=="recurrence" else row["family"]


def calibration_split(rows):
    by_family = defaultdict(set)
    for r in rows:
        by_family[semantic_family(r)].add(r["original_group"])
    groups = set()
    for ids in by_family.values():
        order = sorted(ids,key=lambda key:hashlib.sha256(("vb-cal-3:"+key).encode()).hexdigest())
        groups.update(order[:max(1,len(order)//3)])
    return ([r for r in rows if r["original_group"] not in groups], [r for r in rows if r["original_group"] in groups])


def test(train_rows, tested, model_name, view, split):
    training, calibration = calibration_split(train_rows)
    ids = [{r["original_group"] for r in part} for part in (training,calibration,tested)]
    if any(ids[i]&ids[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError(f"Original problem leakage in {split}")
    model = fit(training,model_name,view)
    quantile, cal_count = conformal(paired(predictions(model,calibration)))
    observed = predictions(model,tested)
    pairs = list(paired(observed,quantile))
    consistent = [r for r in pairs if r["observed_gain_ms"] is not None]
    complete = [r for r in observed if r["verified"]=="True"]
    stats = dict(split=split,method=model_name,features=view,train_groups=len(ids[0]),calibration_groups=cal_count,
                 test_groups=len(ids[2]),test_rows=len(observed),uncensored_rows=len(complete),gain_pairs=len(consistent),
                 interval_q=quantile, gain_mae_ms=np.mean([abs(r["gain_ms"]-r["observed_gain_ms"]) for r in consistent]),
                 interval_pair_coverage=np.mean([r["lo_ms"]<=r["observed_gain_ms"]<=r["hi_ms"] for r in consistent]),
                 mean_interval_width_ms=np.mean([r["hi_ms"]-r["lo_ms"] for r in consistent]))
    by_group = defaultdict(list)
    for r in consistent:
        by_group[r["original_group"]].append(r["lo_ms"]<=r["observed_gain_ms"]<=r["hi_ms"])
    stats["interval_group_coverage"] = np.mean([all(v) for v in by_group.values()])
    stats["total_mae_ms"] = np.mean([abs(num(r,"total_ms")-r["pred_total_ms"]) for r in complete])
    for name in PHASES:
        stats[f"mae_{name}"] = np.mean([abs(num(r,name)-r[f"pred_{name}"]) for r in complete])
    for key in EVENTS:
        terms = [(event(r,key)-r[f"pred_{key}"])**2 for r in observed if np.isfinite(event(r,key))]
        stats[f"brier_{key}"] = np.mean(terms)
        stats[f"n_{key}"] = len(terms)
    return stats, pairs, dict(model=model, interval_q=quantile, level=.8)


def main(args):
    data = read(args.data)
    args.output.mkdir(parents=True)
    train_rows = [r for r in data if r["split"]=="train"]
    holdout = [r for r in data if r["split"]=="holdout"]
    families = sorted({semantic_family(r) for r in holdout})
    splits = [("unseen_seed_or_geometry",train_rows,holdout)]
    splits.extend(("leave_"+family, [r for r in train_rows if semantic_family(r)!=family],
                  [r for r in data if semantic_family(r)==family and r["split"]!="scale"]) for family in families)
    store = []
    for method in METHODS:
        for view in FEATURE_SETS:
            for name, training, testing in splits:
                report, pair, bundle = test(training,testing,method,view,name)
                store.append(report)
                if name == splits[0][0] and (method,view)==PRIMARY:
                    save(args.output/"decision_input.csv",pair)
                    joblib.dump(bundle,args.output/"predictor.joblib",compress=3)
                if name == splits[0][0] and method=="random_forest" and view=="spectral":
                    save(args.output/"spectral_holdout.csv",pair)
                print(json.dumps(report,default=float),flush=True)
    save(args.output/"metrics.csv",store)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args())
