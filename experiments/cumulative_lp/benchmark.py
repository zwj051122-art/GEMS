"""Compare two equivalent production LP formulations using HiGHS and cuPDLPx."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import highspy
import numpy as np


SOLVER_TOL = 1e-8
PRIMAL_CHECK_TOL = 1e-4
OBJECTIVE_CHECK_TOL = 1e-6
TIME_LIMIT_S = 20


@dataclass
class Instance:
    demand: np.ndarray
    capacity: np.ndarray
    cost: np.ndarray
    storage: float

    @property
    def periods(self):
        return len(self.demand)


@dataclass
class Solution:
    status: str
    primal: np.ndarray | None
    dual: np.ndarray | None
    solver_seconds: float | None
    iterations: int | None
    solver_relative_dual_residual: float | None = None
    solver_relative_gap: float | None = None


def production_instance(periods, seed):
    rng = np.random.default_rng(seed)
    demand = rng.integers(8, 13, size=periods) / 10
    capacity = demand + rng.integers(6, 13, size=periods) / 10
    cost = rng.integers(100, 300, size=periods) / 100
    return Instance(demand, capacity, cost, storage=1.5)


def write_mps(instance, formulation, path):
    """Use production columns first in both forms, followed by cumulative totals."""
    started = perf_counter()
    t = instance.periods
    cumulative_demand = np.cumsum(instance.demand)
    # Explicit: P[x] is bounded, with P the lower triangular prefix-sum matrix.
    if formulation == "explicit":
        columns = [(np.arange(k, t), np.ones(t - k)) for k in range(t)]
        costs = instance.cost
        lower = np.zeros(t)
        upper = instance.capacity
        row_lower = cumulative_demand
        row_upper = cumulative_demand + instance.storage
    else:
        # Recurrence: z[k] - z[k-1] - x[k] = 0, with z[-1] fixed at 0.
        columns = [([k], [-1.0]) for k in range(t)]
        columns.extend(([k, k + 1], [1.0, -1.0]) for k in range(t - 1))
        columns.append(([t - 1], [1.0]))
        costs = np.r_[instance.cost, np.zeros(t)]
        lower = np.r_[np.zeros(t), cumulative_demand]
        upper = np.r_[instance.capacity, cumulative_demand + instance.storage]
        row_lower = row_upper = np.zeros(t)

    sizes = [len(rows) for rows, _ in columns]
    lp = highspy.HighsLp()
    lp.num_row_ = t
    lp.num_col_ = len(columns)
    lp.col_cost_ = costs
    lp.col_lower_ = lower
    lp.col_upper_ = upper
    lp.row_lower_ = row_lower
    lp.row_upper_ = row_upper
    lp.col_names_ = [f"x{k}" for k in range(t)] + [
        f"z{k}" for k in range(lp.num_col_ - t)
    ]
    lp.row_names_ = [f"r{k}" for k in range(t)]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.r_[0, np.cumsum(sizes)].astype(np.int32)
    lp.a_matrix_.index_ = np.concatenate([rows for rows, _ in columns]).astype(np.int32)
    lp.a_matrix_.value_ = np.concatenate([vals for _, vals in columns])
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    if model.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError(f"Cannot construct {path.name}")
    if model.writeModel(str(path)) != highspy.HighsStatus.kOk:
        raise RuntimeError(f"Cannot write {path.name}")
    return {
        "rows": t,
        "columns": lp.num_col_,
        "nnz": sum(sizes),
        "mps_bytes": path.stat().st_size,
        "materialize_s": perf_counter() - started,
        "mps_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def solve_highs(path):
    solver = highspy.Highs()
    options = {
        "output_flag": False,
        "solver": "simplex",
        "threads": 1,
        "presolve": "off",
        "primal_feasibility_tolerance": SOLVER_TOL,
        "dual_feasibility_tolerance": SOLVER_TOL,
        "time_limit": float(TIME_LIMIT_S),
    }
    for name, value in options.items():
        if solver.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"Cannot set HiGHS option {name}")
    if solver.readModel(str(path)) != highspy.HighsStatus.kOk:
        raise RuntimeError(f"Cannot read {path.name}")
    solver.run()
    status = solver.modelStatusToString(solver.getModelStatus())
    values = solver.getSolution()
    stats = solver.getInfo()
    return Solution(
        status,
        np.asarray(values.col_value) if values.value_valid else None,
        np.asarray(values.row_dual) if values.dual_valid else None,
        solver.getRunTime(),
        stats.simplex_iteration_count,
    )


def solve_cupdlpx(binary, path, output):
    output.mkdir()
    try:
        process = subprocess.run(
            [
                str(binary), "--no_presolve", "--opt_norm", "linf",
                "--eps_opt", str(SOLVER_TOL), "--eps_feas", str(SOLVER_TOL),
                "--time_limit", str(TIME_LIMIT_S), "--quiet",
                str(path), str(output),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=TIME_LIMIT_S + 15, check=False,
        )
    except subprocess.TimeoutExpired:
        return Solution("Process timeout", None, None, None, None)
    summary = output / f"{path.stem}_summary.txt"
    if process.returncode != 0 or not summary.exists():
        (output / "process.log").write_text(process.stdout, encoding="utf-8")
        return Solution(f"Process failure ({process.returncode})", None, None, None, None)
    stats = dict(
        (key.strip(), value.strip())
        for line in summary.read_text().splitlines()
        if ":" in line
        for key, value in [line.split(":", 1)]
    )
    primal_path = output / f"{path.stem}_primal_solution.txt"
    dual_path = output / f"{path.stem}_dual_solution.txt"
    return Solution(
        stats["Termination Reason"],
        np.loadtxt(primal_path, ndmin=1) if primal_path.exists() else None,
        np.loadtxt(dual_path, ndmin=1) if dual_path.exists() else None,
        float(stats["Runtime (sec)"]),
        int(stats["Iterations Count"]),
        float(stats["Relative Dual Residual"]),
        float(stats["Relative Objective Gap"]),
    )


def original_metrics(instance, formulation, solution):
    """Recover x and certify it against the original bounds and cumulative rows."""
    result = {
        "objective": None,
        "max_primal_violation": None,
        "dual_lower_bound": None,
        "relative_certificate_gap": None,
    }
    t = instance.periods
    expected_cols = t if formulation == "explicit" else 2 * t
    if solution.primal is None or len(solution.primal) != expected_cols:
        return result
    x = solution.primal[:t]
    if not np.isfinite(x).all():
        return result
    demand = np.cumsum(instance.demand)
    cumulative = np.cumsum(x)
    result["objective"] = float(instance.cost @ x)
    result["max_primal_violation"] = float(max(
        0.0, np.max(-x), np.max(x - instance.capacity),
        np.max(demand - cumulative), np.max(cumulative - demand - instance.storage),
    ))
    if solution.dual is None or len(solution.dual) != t or not np.isfinite(solution.dual).all():
        return result
    dual = solution.dual
    if formulation == "recurrence":
        # Each original row price is the next recurrence price minus the current one.
        dual = np.r_[dual[1:], 0.0] - dual
    reduced_cost = instance.cost - np.cumsum(dual[::-1])[::-1]
    # Evaluate the Lagrangian infimum over finite production bounds; this is a
    # lower bound even when the solver returns approximate row prices.
    lower_bound = (
        np.where(dual >= 0, demand, demand + instance.storage) @ dual
        + instance.capacity @ np.minimum(reduced_cost, 0)
    )
    result["dual_lower_bound"] = float(lower_bound)
    result["relative_certificate_gap"] = float(
        abs(result["objective"] - lower_bound) / max(1.0, abs(result["objective"]))
    )
    return result


def run_case(instance, seed, stage, forms, binary, work, repeats, known_optimum=None):
    work.mkdir()
    paths = {form: work / f"{form}.mps" for form in forms}
    definitions = {form: write_mps(instance, form, path) for form, path in paths.items()}
    records = []
    for repeat in range(repeats + 1):
        order = forms if repeat % 2 == 0 else forms[::-1]
        for form in order:
            path = paths[form]
            for backend in ("HiGHS", "cuPDLPx"):
                started = perf_counter()
                if backend == "HiGHS":
                    solution = solve_highs(path)
                else:
                    solution = solve_cupdlpx(binary, path, work / f"{form}-gpu-{repeat}")
                metrics = original_metrics(instance, form, solution)
                records.append({
                    "stage": stage, "periods": instance.periods, "seed": seed,
                    "formulation": form, "backend": backend, "repeat": repeat,
                    **definitions[form], "status": solution.status,
                    "pipeline_s": perf_counter() - started,
                    "solver_s": solution.solver_seconds, "iterations": solution.iterations,
                    "solver_relative_dual_residual": solution.solver_relative_dual_residual,
                    "solver_relative_gap": solution.solver_relative_gap, **metrics,
                })
    reference = records[0]["objective"] if known_optimum is None else known_optimum
    if records[0]["status"].lower() != "optimal" or reference is None:
        raise RuntimeError(f"No optimal explicit HiGHS reference for {work.name}")
    for row in records:
        objective = row["objective"]
        row["reference_objective"] = reference
        row["relative_objective_error"] = (
            abs(objective - reference) / max(1.0, abs(reference))
            if objective is not None else None
        )
        row["passes_quality"] = (
            row["status"].lower() in ("optimal", "termination_reason_optimal")
            and row["max_primal_violation"] is not None
            and row["max_primal_violation"] <= PRIMAL_CHECK_TOL
            and row["relative_objective_error"] <= OBJECTIVE_CHECK_TOL
            and row["relative_certificate_gap"] is not None
            and row["relative_certificate_gap"] <= OBJECTIVE_CHECK_TOL
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cupdlpx", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--periods", nargs="+", type=int, default=[64, 256, 512])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 0 or min(args.periods) < 1:
        parser.error("periods must be positive and repeats nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True)
    binary = args.cupdlpx.resolve(strict=True)
    baseline = Instance(np.array([1., 1.]), np.array([2., 2.]), np.array([1., 2.]), 1.)
    metadata = {
        "highs": highspy.Highs().version(), "numpy": np.__version__,
        "solver_tol": SOLVER_TOL, "max_primal_violation": PRIMAL_CHECK_TOL,
        "max_relative_objective_error_and_cert_gap": OBJECTIVE_CHECK_TOL,
        "time_limit_s": TIME_LIMIT_S, "presolve": False, "cpu_threads": 1,
        "repeat_zero": "First invocation for each backend and formulation; excluded from repeated timing statistics.",
    }
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (output / "runs.csv").open("w", newline="") as file:
        rows = run_case(baseline, 0, "baseline", ["explicit"], binary,
                        output / "baseline", args.repeats, known_optimum=2.0)
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        print(f"baseline: {sum(row['passes_quality'] for row in rows)}/{len(rows)} pass", flush=True)
        if not all(row["passes_quality"] for row in rows):
            raise SystemExit("Analytical baseline failed; see runs.csv")
        if not args.baseline_only:
            for periods in args.periods:
                for seed in args.seeds:
                    rows = run_case(
                        production_instance(periods, seed), seed, "cumulative",
                        ["explicit", "recurrence"], binary, output / f"t{periods}-seed{seed}",
                        args.repeats,
                    )
                    writer.writerows(rows)
                    file.flush()
                    passed = sum(row["passes_quality"] for row in rows)
                    print(f"T={periods}, seed={seed}: {passed}/{len(rows)} pass", flush=True)


if __name__ == "__main__":
    main()
