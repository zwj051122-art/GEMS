"""Fit held-out performance baselines and export a portable decision model."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


BASE = ("rows", "cols", "nnz", "gpu_compute", "gpu_mib", "gpu_cores", "limit_s")
STRUCTURE = (
    "density", "max_row_nnz", "max_col_nnz", "mean_row_nnz", "mean_col_nnz", "std_row_nnz", "std_col_nnz",
    "balanced", "component_count", "blocks", "cumulative_periods", "coupling_nnz", "rho",
    "active_coupling_rows", "active_coupling_cols", "effective_coupling_rows", "max_coupling_row_nnz",
    "p95_coupling_row_nnz", "max_coupling_col_nnz", "avg_blocks_per_row", "max_blocks_per_row",
    "avg_span_fraction", "max_span_fraction", "median_column_gap", "network_recognized", "scenario_recognized",
)


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def vector(row, schema):
    numbers = [float(row.get(name) or 0) for name in schema["numeric"]]
    labels = [float(row.get(field) == level) for field, levels in schema["categorical"].items() for level in levels]
    return np.asarray(numbers + labels, dtype=np.float32)


def restricted_time(row):
    analysis = float(row.get("analysis_ms", 0))
    horizon = float(row["limit_s"]) * 1000 + 1000
    return (min(float(row["time_ms"]), horizon) if row["passes"] == "True" else horizon) + analysis


def exported(forest):
    return [dict(left=t.tree_.children_left.tolist(), right=t.tree_.children_right.tolist(),
                 feature=t.tree_.feature.tolist(), threshold=t.tree_.threshold.tolist(),
                 value=t.tree_.value[:, 0, 0].tolist()) for t in forest.estimators_]


def leaf(tree, v):
    node = 0
    while tree["left"][node] >= 0:
        feature, threshold = tree["feature"][node], tree["threshold"][node]
        node = tree["left"][node] if float(v[feature]) <= threshold else tree["right"][node]
    return tree["value"][node]


def predict(bundle, row):
    vectorized = vector(row, bundle["schema"])
    scores = {name: float(np.mean([leaf(t, vectorized) for t in forest]))
              for name, forest in bundle["trees"].items()}
    if row["backend"] == "highs":
        scores["memory_mib"] = 0.
    return scores


def fit(rows, full):
    from sklearn.ensemble import RandomForestRegressor

    categories = ["candidate", "backend"] + (["coupling_topology"] if full else [])
    schema = dict(numeric=list(BASE + (STRUCTURE if full else ())),
                  categorical={key: sorted({row[key] for row in rows}) for key in categories})
    x = np.stack([vector(r, schema) for r in rows])
    mem_rows = np.asarray([bool(r["peak_gpu_mib"]) for r in rows])
    targets = {
        "restricted_ms": (x, [restricted_time(r) for r in rows]),
        "quality_probability": (x, [int(r["passes"] == "True") for r in rows]),
        "memory_mib": (x[mem_rows], [float(r["peak_gpu_mib"]) for r in rows if r["peak_gpu_mib"]]),
    }
    forests = {}
    for name, (values, target) in targets.items():
        model = RandomForestRegressor(n_estimators=48, max_depth=7, min_samples_leaf=3,
                                      random_state=20321, n_jobs=2).fit(values, target)
        forests[name] = exported(model)
    return dict(schema=schema, trees=forests, gpu_names=sorted({r["gpu_name"] for r in rows}),
                native_limits_s=sorted({float(r["limit_s"]) for r in rows}),
                scope="cold candidate and structure analysis cost on calibration hardware; trial time truncated at solver cap plus 1 s")


def evaluate(name, mode, bundle, rows):
    actual = np.asarray([restricted_time(row) for row in rows])
    predictions = [predict(bundle, row) for row in rows]
    runtime = np.asarray([row["restricted_ms"] for row in predictions])
    quality = np.asarray([row["quality_probability"] for row in predictions])
    passed = np.asarray([row["passes"] == "True" for row in rows], dtype=float)
    mem = [abs(float(row["peak_gpu_mib"]) - pred["memory_mib"])
           for row, pred in zip(rows, predictions) if row["peak_gpu_mib"]]
    stats = dict(split=name, model=mode, cases=len({row["case"] for row in rows}), trials=len(rows),
                 verified_count=int(passed.sum()), censored_count=sum(row["censored"] == "True" for row in rows),
                 restricted_time_mae_ms=float(np.mean(abs(runtime - actual))),
                 restricted_time_log_mae=float(np.mean(abs(np.log1p(runtime) - np.log1p(actual)))),
                 gpu_memory_mae_mib=float(np.mean(mem)), gpu_memory_test_coverage=len(mem),
                 quality_brier=float(np.mean(np.square(quality - passed))))
    per_row = [dict(split=name, model=mode, case=r["case"], family=r["family"], candidate=r["candidate"],
                    limit_s=r["limit_s"], actual_ms=r["time_ms"], restricted_ms=target,
                    actual_gpu_mib=r["peak_gpu_mib"], actual_verified=r["passes"], actual_censored=r["censored"],
                    predicted_restricted_ms=p["restricted_ms"], predicted_peak_gpu_mib=p["memory_mib"],
                    predicted_quality_probability=p["quality_probability"])
               for r, p, target in zip(rows, predictions, actual)]
    return stats, per_row


def savecsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(args):
    rows = load_rows(args.trials)
    train_rows = [r for r in rows if r["holdout"] == "False"]
    holdout = [r for r in rows if r["holdout"] == "True"]
    assert not {r["case"] for r in train_rows} & {r["case"] for r in holdout}
    args.output.mkdir(parents=True)
    splits = [("unseen_seed", train_rows, holdout)]
    for family in sorted({r["family"] for r in rows}):
        splits.append((f"unseen_family_{family}", [r for r in train_rows if r["family"] != family],
                       [r for r in rows if r["family"] == family]))
    summary, table = [], []
    for name, training, tested in splits:
        for mode in ("size_only", "structure"):
            bundle = fit(training, mode == "structure")
            stat, details = evaluate(name, mode, bundle, tested)
            summary.append(stat)
            table.extend(details)
            if name == "unseen_seed" and mode == "structure":
                (args.output / "model.json").write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
            print(json.dumps(stat), flush=True)
    savecsv(args.output / "metrics.csv", summary)
    savecsv(args.output / "predictions.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
