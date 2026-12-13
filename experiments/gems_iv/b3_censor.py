"""Evaluate B3 layout choices with a common administrative deadline."""

from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

import numpy as np


MODES = ("csr", "split", "direct", "fused")
POLICIES = {
    "rho_only": ("rho",),
    "geometry_rho": ("rho", "log_blocks", "log_width"),
    "topology": ("rho", "log_blocks", "log_width", "log_max_row_nnz",
                 "effective_row_fraction", "relative_fanout", "avg_span_fraction", "log_column_gap"),
}


def features(row):
    return dict(
        rho=float(row["rho"]),
        log_blocks=np.log(float(row["blocks"])),
        log_width=np.log(float(row["block_vars"])),
        log_max_row_nnz=np.log1p(float(row["max_coupling_row_nnz"])),
        effective_row_fraction=float(row["effective_coupling_rows"]) / float(row["active_coupling_rows"]),
        relative_fanout=float(row["avg_blocks_per_row"]) / float(row["blocks"]),
        avg_span_fraction=float(row["avg_span_fraction"]),
        log_column_gap=np.log1p(float(row["median_column_gap"])),
    )


def load_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def outcome(row, horizon):
    time = float(row["api_wall_ms"])
    valid = row["passes"] in (True, "True")
    if valid:
        return min(time, horizon), time <= horizon, "event" if time <= horizon else "past_horizon"
    if int(row["status"]) == 5:
        return horizon, False, "time_limit"
    return horizon, False, "terminal_failure"


def predict(train, target, field_names, restricted):
    def to_vector(row):
        values = features(row)
        return [values[name] for name in field_names]

    matrix = np.asarray([to_vector(row) for row in train])
    scale = np.maximum(matrix.std(axis=0), 1e-9)
    distance = np.linalg.norm((matrix - to_vector(target)) / scale, axis=1)
    # Include distance ties to avoid choosing an arbitrary topology from a matched group.
    boundary = min(4, len(distance) - 1)
    threshold = np.partition(distance, boundary)[boundary]
    neighbors = np.flatnonzero(distance <= threshold + 1e-10)
    weights = 1 / (.10 + distance[neighbors])
    results = np.asarray([[restricted[train[i]["case"], mode][0] for mode in MODES] for i in neighbors])
    return dict(zip(MODES, np.average(results, axis=0, weights=weights)))


def choose(predicted):
    layout = min(MODES, key=predicted.get)
    if predicted[layout] >= .90 * predicted["csr"]:
        return "csr"
    return layout


def agreement(observed, predicted):
    comparable, score = 0, 0.
    for left, right in combinations(MODES, 2):
        first, second = observed[left], observed[right]
        # A success before the horizon resolves its comparison with a censor at the horizon.
        delta = first[0] - second[0]
        if not (first[1] or second[1]) or abs(delta) <= .5:
            continue
        comparable += 1
        estimated = predicted[left] - predicted[right]
        score += .5 if abs(estimated) <= .5 else float(np.sign(delta) == np.sign(estimated))
    return comparable, score


def evaluate(structures, solves, budget_ms):
    by_case = defaultdict(set)
    for row in solves:
        case, mode = row["case"], row["mode"]
        if mode not in MODES or mode in by_case[case] or float(row["api_wall_ms"]) <= 0:
            raise ValueError(f"Invalid or duplicate layout observation in {case}")
        by_case[case].add(mode)
    if set(by_case) != {row["case"] for row in structures} or any(modes != set(MODES) for modes in by_case.values()):
        raise ValueError("The paired grid needs all four layouts for each emitted case")
    censor_times = [float(row["api_wall_ms"]) for row in solves if int(row["status"]) == 5]
    horizon = min(budget_ms, *censor_times) if censor_times else budget_ms
    restricted = {(row["case"], row["mode"]): outcome(row, horizon) for row in solves}
    annotated = [dict(**row, restricted_ms=restricted[row["case"], row["mode"]][0],
                      horizon_ms=horizon, verified_by_horizon=restricted[row["case"], row["mode"]][1],
                      outcome=restricted[row["case"], row["mode"]][2]) for row in solves]
    train = [row for row in structures if row["split"] == "train"]
    holdout = [row for row in structures if row["split"] == "holdout"]
    if not train or not holdout or {r["seed"] for r in train} & {r["seed"] for r in holdout}:
        raise ValueError("Training and held-out seeds must be distinct")
    predictions, decisions = [], []
    for row in holdout:
        case = row["case"]
        observed = {mode: restricted[case, mode] for mode in MODES}
        verified = [mode for mode in MODES if observed[mode][1]]
        best = min(verified, key=lambda mode: observed[mode][0], default=None)
        best_ms = observed[best][0] if best is not None else horizon
        for label, field_names in POLICIES.items():
            predicted = predict(train, row, field_names, restricted)
            selected = choose(predicted)
            comparable, rank_score = agreement(observed, predicted)
            observed_selected = observed[selected]
            predictions.extend(dict(case=case, subgroup=row["subgroup"], policy=label, mode=mode,
                                    predicted_restricted_ms=predicted[mode], observed_restricted_ms=observed[mode][0],
                                    verified_by_horizon=observed[mode][1], outcome=observed[mode][2]) for mode in MODES)
            decisions.append(dict(case=case, subgroup=row["subgroup"], policy=label, selected=selected,
                                  verified_by_horizon=observed_selected[1], selected_restricted_ms=observed_selected[0],
                                  best_by_horizon=best, best_restricted_ms=best_ms,
                                  csr_restricted_ms=observed["csr"][0],
                                  restricted_regret_ms=observed_selected[0] - best_ms,
                                  comparable_pairs=comparable, correct_pair_score=rank_score))
    summary = dict(
        budget_ms=budget_ms, horizon_ms=horizon, training_instances=len(train), heldout_instances=len(holdout),
        observations=len(annotated), heldout_with_verified_layout=sum(
            any(restricted[row["case"], mode][1] for mode in MODES) for row in holdout),
        outcome_counts={label: sum(row["outcome"] == label for row in annotated)
                        for label in ("event", "time_limit", "past_horizon", "terminal_failure")},
        policies={},
    )
    for label in POLICIES:
        cohort = [r for r in decisions if r["policy"] == label]
        scored = sum(r["comparable_pairs"] for r in cohort)
        summary["policies"][label] = dict(
            verified_selections=sum(r["verified_by_horizon"] for r in cohort),
            fastest_selections=sum(r["selected"] == r["best_by_horizon"] for r in cohort),
            mean_restricted_time_ms=fmean(r["selected_restricted_ms"] for r in cohort),
            mean_restricted_regret_ms=fmean(r["restricted_regret_ms"] for r in cohort),
            comparable_pairs=scored, pairwise_concordance=sum(r["correct_pair_score"] for r in cohort) / scored
            if scored else None,
        )
    summary["csr_mean_restricted_time_ms"] = fmean(restricted[row["case"], "csr"][0] for row in holdout)
    return annotated, decisions, predictions, summary


def report(directory, budget_ms):
    structures, solves = (load_rows(directory / name) for name in ("structures.csv", "solves.csv"))
    annotated, decisions, predictions, summary = evaluate(structures, solves, budget_ms)
    write_rows(directory / "restricted_solves.csv", annotated)
    write_rows(directory / "holdout.csv", decisions)
    write_rows(directory / "predictions.csv", predictions)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=.6)
    args = parser.parse_args()
    print(json.dumps(report(args.data, args.limit * 1000), indent=2))
