"""Fit and evaluate a rule-specific break-even model with matched trial costs."""

import argparse
from collections import defaultdict
import csv
import json
from math import floor, log1p
from pathlib import Path
from statistics import mean, median
from time import perf_counter


COSTS = ("analysis_ms", "reform_ms", "export_ms", "baseline_delivery_ms", "candidate_delivery_ms",
         "baseline_api_ms", "candidate_api_ms", "baseline_iteration_count", "candidate_iteration_count")
FEATURES = ("rows", "cols", "nnz", "blocks", "max_row_nnz", "max_coupling_row_nnz")


def load(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        names = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, names)
        writer.writeheader()
        writer.writerows(rows)


def med(rows, key):
    return median(float(row[key]) for row in rows)


def delivered(row):
    return sum(float(row[key]) for key in ("native_ms", "primal_recovery_ms", "solution_verify_ms"))


def pairs(trials):
    groups = defaultdict(list)
    for row in trials:
        groups[row["case"], row["route"], row["session"]].append(row)
    for (case, rule, session), candidate in groups.items():
        if rule in ("base", "coupled_base") or session != "cold":
            continue
        base_rule = "coupled_base" if rule == "B3" else "base"
        base = groups.get((case, base_rule, "cold"))
        if not base:
            raise ValueError(f"Missing cold baseline for {case} {rule}")
        src = candidate[0]
        keys = (*FEATURES, "host_parse_ms", "out_rows", "out_cols", "out_nnz")
        record = dict(case=case, family=src["family"], split=src["split"], seed=int(src["seed"]),
                      rule=rule, layout_rows_reordered=src["layout_rows_reordered"] == "True",
                      **{key: float(src[key]) for key in keys})
        if not all(r["passes"] == "True" for r in base + candidate):
            yield dict(**record, status="censored_pair", matched_limit_s=float(src["limit_s"]))
            continue
        analysis, reform, export = (med(candidate, name) for name in ("rule_analysis_ms", "reform_ms", "export_ms"))
        direct, changed = median(map(delivered, base)), median(map(delivered, candidate))
        pre = analysis + reform + export
        saving = direct - changed - pre
        b_warm = groups.get((case, base_rule, "warm"))
        c_warm = groups.get((case, rule, "warm"))
        warm_saving, break_even = None, None
        if b_warm and c_warm and all(r["passes"] == "True" for r in b_warm + c_warm):
            warm_saving = median(map(delivered, b_warm)) - median(map(delivered, c_warm))
            if saving > 0:
                break_even = 1
            elif warm_saving > 0:
                break_even = 2 + floor(-saving/warm_saving)
        yield dict(**record, status="paired", matched_limit_s=float(src["limit_s"]),
                   analysis_ms=analysis, reform_ms=reform, export_ms=export, preparation_ms=pre,
                   baseline_delivery_ms=direct, candidate_delivery_ms=changed,
                   baseline_total_ms=record["host_parse_ms"]+direct,
                   candidate_total_ms=record["host_parse_ms"]+pre+changed,
                   baseline_api_ms=med(base, "api_ms"), candidate_api_ms=med(candidate, "api_ms"),
                   baseline_native_parse_ms=med(base, "native_parse_ms"), candidate_native_parse_ms=med(candidate, "native_parse_ms"),
                   baseline_step_ms=med(base, "step_ms"), candidate_step_ms=med(candidate, "step_ms"),
                   baseline_iteration_count=med(base, "iterations"), candidate_iteration_count=med(candidate, "iterations"),
                   native_delivery_savings_ms=direct-changed, end_to_end_savings_ms=saving,
                   warm_savings_ms=warm_saving, break_even_invocations=break_even)


def distance(row, other):
    return sum(abs(log1p(row[k])-log1p(other[k])) for k in FEATURES) + (
        0.75 if row["layout_rows_reordered"] != other["layout_rows_reordered"] else 0.)


def predict(items, row):
    neighbors = sorted(items, key=lambda item: distance(row, item))[:3]
    if not neighbors:
        return None
    weights = [1/(.15+distance(row, n)) for n in neighbors]
    guess = {key: sum(w*r[key] for w, r in zip(weights, neighbors))/sum(weights) for key in COSTS}
    guess["savings_ms"] = (guess["baseline_delivery_ms"] - guess["candidate_delivery_ms"] - guess["analysis_ms"]
                           - guess["reform_ms"] - guess["export_ms"])
    return guess


def bucket(row):
    return row["family"] + "/" + row["rule"]


def train(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["status"] == "paired":
            keys = ("case", *FEATURES, "layout_rows_reordered", *COSTS, "end_to_end_savings_ms")
            groups[bucket(row)].append({k: row[k] for k in keys})
    fitted = {}
    for key, items in groups.items():
        errors = [abs(r["end_to_end_savings_ms"]-predict([x for x in items if x["case"] != r["case"]], r)["savings_ms"])
                  for r in items] if len(items) >= 2 else []
        tolerance = sorted(errors)[floor(.75*(len(errors)-1))] if errors else None
        fitted[key] = dict(items=items, empirical_margin_ms=tolerance,
                           nnz_min=min(r["nnz"] for r in items), nnz_max=max(r["nnz"] for r in items))
    return fitted


def score(model, row):
    group = model.get(bucket(row))
    if group is None or not group["nnz_min"] <= row["nnz"] <= group["nnz_max"]:
        return dict(scope="outside_calibration", accept_cost_aware=False, accept_positive=False)
    value = predict(group["items"], row)
    margin = max(5., .03*value["baseline_delivery_ms"], group["empirical_margin_ms"] or 0.)
    return dict(scope="calibrated", **{f"predicted_{k}": v for k, v in value.items()}, guard_margin_ms=margin,
                accept_cost_aware=value["savings_ms"] > margin, accept_positive=value["savings_ms"] > 0)


def evaluate(paired, model):
    for pair in paired:
        if pair["split"] == "train" or pair["status"] != "paired":
            continue
        started = perf_counter()
        result = score(model, pair)
        prediction_ms = 1000*(perf_counter()-started)
        gain = pair["end_to_end_savings_ms"]
        evaluated = dict(**pair, **result, prediction_ms=prediction_ms, measured_fastest="rewrite" if gain > 0 else "original")
        for label in ("cost_aware", "positive"):
            accept = result[f"accept_{label}"]
            # Analysis has already run when the candidate reaches the cost gate.
            realized = (gain if accept else -pair["analysis_ms"]) - prediction_ms
            evaluated[f"realized_savings_{label}_ms"] = realized
            evaluated[f"regret_{label}_ms"] = max(0., gain) - realized
        yield evaluated


def summarize(rows):
    held = [r for r in rows if r["split"] == "holdout" and r["scope"] == "calibrated"]
    summary = dict(holdout_pairs=len(held), holdout_cases=len({r["case"] for r in held}),
                   measured_rewrites_faster=sum(r["end_to_end_savings_ms"] > 0 for r in held),
                   decision_ms_median=median(r["prediction_ms"] for r in held),
                   net_savings_mae_ms=mean(abs(r["predicted_savings_ms"]-r["end_to_end_savings_ms"]) for r in held),
                   preparation_mae_ms=mean(abs(sum(r[f"predicted_{k}"] for k in COSTS[:3])-r["preparation_ms"]) for r in held),
                   baseline_iteration_mae=mean(abs(r["predicted_baseline_iteration_count"]-r["baseline_iteration_count"]) for r in held),
                   candidate_iteration_mae=mean(abs(r["predicted_candidate_iteration_count"]-r["candidate_iteration_count"]) for r in held),
                   always_rewrite_mean_savings_ms=mean(r["end_to_end_savings_ms"] for r in held),
                   oracle_mean_savings_ms=mean(max(0., r["end_to_end_savings_ms"]) for r in held),
                   policies={})
    for policy in ("positive", "cost_aware"):
        selected = [r for r in held if r[f"accept_{policy}"]]
        summary["policies"][policy] = dict(selected=len(selected),
            slower_selected=sum(r[f"realized_savings_{policy}_ms"] < 0 for r in selected),
            mean_realized_savings_ms=mean(r[f"realized_savings_{policy}_ms"] for r in held),
            mean_regret_ms=mean(r[f"regret_{policy}_ms"] for r in held))
    return summary


def main(args):
    args.output.mkdir(parents=True)
    paired = list(pairs(load(args.trials)))
    model = train(paired)
    evaluations = list(evaluate(paired, model))
    summary = summarize(evaluations)
    save(args.output / "paired_costs.csv", paired)
    save(args.output / "heldout_decisions.csv", evaluations)
    (args.output / "cost_model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    (args.output / "prediction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
