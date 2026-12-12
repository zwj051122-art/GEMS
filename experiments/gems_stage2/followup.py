"""LP solve controls, prefix scan and GAP transfer experiments."""

import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cupy as cp
from cupyx.scipy import sparse as gpu_sparse
import highspy
import numpy as np
from scipy import sparse

from block_structure import RATIOS, event_time, matrices

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cumulative_lp"))
from benchmark import solve_cupdlpx, solve_highs


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_lp(path, a, cost, row_lo, row_hi):
    matrix = a.tocsc()
    m, n = matrix.shape
    lp = highspy.HighsLp()
    lp.num_row_, lp.num_col_ = m, n
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, np.zeros(n), np.ones(n)
    lp.row_lower_, lp.row_upper_ = row_lo, row_hi
    lp.col_names_ = [f"x{j}" for j in range(n)]
    lp.row_names_ = [f"r{i}" for i in range(m)]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = matrix.indptr
    lp.a_matrix_.index_ = matrix.indices
    lp.a_matrix_.value_ = matrix.data
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    if model.passModel(lp) != highspy.HighsStatus.kOk or model.writeModel(str(path)) != highspy.HighsStatus.kOk:
        raise RuntimeError(path)


@contextmanager
def layout_environment(mode, blocks):
    keys = ("GEMS_LAYOUT", "GEMS_BLOCKS")
    original = {key: os.environ.get(key) for key in keys}
    if mode in ("separate", "batched"):
        os.environ.update(GEMS_LAYOUT=mode, GEMS_BLOCKS=str(blocks))
    else:
        for key in keys:
            os.environ.pop(key, None)
    try:
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def solver_sample(mode, binary, model, output, a, cost, lo, hi, reference, k):
    start = perf_counter()
    with layout_environment(mode, k):
        sol = solve_highs(model) if mode == "highs" else solve_cupdlpx(binary, model, output)
    status, x = sol.status, sol.primal
    objective = rel_error = violation = dual_gap = None
    if x is not None and len(x) == len(cost) and np.isfinite(x).all():
        ax = a @ x
        violation = float(max(0, np.max(lo - ax), np.max(ax - hi), np.max(-x), np.max(x - 1)))
        objective = float(cost @ x)
        rel_error = abs(objective - reference) / max(1, abs(reference))
        if sol.dual is not None and np.isfinite(sol.dual).all():
            # Upper-only rows require nonpositive row prices in a minimization LP.
            dual = np.where(np.isfinite(lo), sol.dual, np.minimum(sol.dual, 0))
            row_bounds = np.where(dual > 0, lo, hi)
            lower = float(row_bounds @ dual + np.minimum(cost - a.T @ dual, 0).sum())
            dual_gap = abs(objective - lower) / max(1, abs(reference))
    time_ms = (perf_counter() - start) * 1000
    if x is not None:
        np.save(output.with_suffix(".npy"), x)
    return dict(mode=mode, status=status, wall_ms=time_ms, iterations=sol.iterations,
                legacy_runtime_ms=None if sol.solver_seconds is None else sol.solver_seconds * 1e3,
                objective=objective, relative_objective_error=rel_error, max_primal_violation=violation,
                relative_dual_certificate_gap=dual_gap,
                passes=(status.lower() == "optimal" and violation is not None and violation <= 1e-4
                        and rel_error <= 1e-6 and dual_gap is not None and dual_gap <= 1e-6))


def b1_solves(args, output):
    rows = []
    for k, width, rho in [(4, 256, 0), (16, 256, 0)] + [(64, 128, rho) for rho in RATIOS]:
        case = output / f"b1-lp-{k}-{width}-{rho:g}"
        case.mkdir()
        local, coupling = matrices(k, width, rho, 119)
        a = sparse.vstack((local, coupling), format="csr")
        rng = np.random.default_rng(1007)
        x = rng.choice([0.0, 0.5, 1.0], size=a.shape[1], p=[0.4, 0.2, 0.4])
        y = rng.uniform(-0.4, 0.4, a.shape[0])
        cost = a.T @ y + (1 - 2 * x) * rng.uniform(0.2, 1.0, a.shape[1])
        rhs = a @ x
        reference = float(cost @ x)
        np.savez_compressed(case / "certificate.npz", primal=x, row_dual=y, rhs=rhs, cost=cost)
        model = case / "global.mps"
        write_lp(model, a, cost, rhs, rhs)
        metadata = dict(blocks=k, block_vars=width, variables=a.shape[1], constraints=a.shape[0],
                        nnz=a.nnz, rho=coupling.nnz / a.nnz, reference_objective=reference)
        (case / "structure.json").write_text(json.dumps(metadata, indent=2))
        methods = ("highs", "global", "separate", "batched") if k <= 16 else ("highs", "global")
        for repeat in range(-1, args.solve_repeats):
            order = methods if repeat % 2 == 0 else methods[::-1]
            for mode in order:
                row = solver_sample(mode, args.layout_cli if k <= 16 else args.cupdlpx, model,
                                    case / f"{mode}-{repeat:+d}", a, cost, rhs, rhs, reference, k)
                if repeat >= 0:
                    rows.append({**metadata, "repeat": repeat, **row})
        save_csv(output / "lp_solves.csv", rows)
        print(case.name, sum(row["passes"] for row in rows), "/", len(rows), flush=True)


def scan_tests(output):
    results = []
    rng = np.random.default_rng(119)
    for periods in (64, 256, 512):
        index = np.arange(periods)
        prefix = sparse.csr_matrix(index[:, None] >= index[None, :], dtype=np.float64)
        difference = sparse.diags((-np.ones(periods - 1), np.ones(periods)), (-1, 0), format="csr")
        recurrence = sparse.hstack((-sparse.eye(periods), difference), format="csr")
        sparse.save_npz(output / f"prefix-{periods}.npz", prefix)
        sparse.save_npz(output / f"recurrence-{periods}.npz", recurrence)
        x = rng.uniform(-1, 1, (64, periods))
        expected = np.cumsum(x, axis=1)
        np.savez_compressed(output / f"scan-{periods}-check.npz", x=x, cumulative=expected)
        data = cp.asarray(x)
        prefix_gpu, recurrence_gpu = gpu_sparse.csr_matrix(prefix), gpu_sparse.csr_matrix(recurrence)
        pair = cp.asarray(np.r_[x[0], expected[0]])
        methods = (
            ("explicit_spmv", lambda: prefix_gpu @ data[0], expected[0], 1),
            ("recurrence_residual_spmv", lambda: recurrence_gpu @ pair, np.zeros(periods), 1),
            ("single_scan", lambda: cp.cumsum(data[0]), expected[0], 1),
            ("64_separate_scans", lambda: cp.stack([cp.cumsum(v) for v in data]), expected, 64),
            ("64_batched_scans", lambda: cp.cumsum(data, axis=1), expected, 64),
        )
        for name, fn, reference, batch in methods:
            for repeat, gpu_ms, wall_ms, value in event_time(fn):
                actual = value.get()
                np.testing.assert_allclose(actual, reference, atol=1e-11, rtol=1e-12)
                results.append(dict(periods=periods, method=name, sequences=batch, repeat=repeat,
                                    cuda_event_ms=gpu_ms, wall_ms=wall_ms,
                                    max_abs_error=float(np.max(np.abs(actual - reference)))))
    save_csv(output / "scan.csv", results)


def read_gap(path):
    words = np.fromstring(path.read_text(), dtype=np.int64, sep=" ")
    cursor = 1
    for i in range(words[0]):
        machines, tasks = words[cursor:cursor + 2]
        cursor += 2
        cells = machines * tasks
        gain = words[cursor:cursor + cells].reshape(machines, tasks)
        use = words[cursor + cells:cursor + 2 * cells].reshape(machines, tasks)
        cursor += 2 * cells
        capacity = words[cursor:cursor + machines]
        cursor += machines
        yield i + 1, gain, use, capacity
    if cursor != len(words):
        raise ValueError(f"Invalid GAP data in {path}")


def simplex(v, xp, ranks):
    sorted_v = xp.sort(v, axis=-1)[..., ::-1]
    prefix = xp.cumsum(sorted_v, axis=-1) - 1
    rank = xp.sum(sorted_v - prefix / ranks > 0, axis=-1, keepdims=True)
    shift = xp.take_along_axis(prefix, rank - 1, axis=-1) / rank
    return xp.maximum(v - shift, 0)


def gap(args, output):
    solve_rows, projection_rows = [], []
    seen = set()
    for index, cost_matrix, resources, capacity in read_gap(args.gap):
        machines, tasks = cost_matrix.shape
        if (machines, tasks) in seen:
            continue
        seen.add((machines, tasks))
        case = output / f"{args.gap.stem}-{index}-{machines}x{tasks}"
        case.mkdir()
        task = np.repeat(np.arange(tasks), machines)
        machine = np.tile(np.arange(machines), tasks)
        col = np.arange(machines * tasks)
        local = sparse.coo_matrix((np.ones_like(col), (task, col)), shape=(tasks, col.size)).tocsr()
        coord = sparse.coo_matrix((resources.T.ravel(), (machine, col)),
                                  shape=(machines, col.size)).tocsr()
        a = sparse.vstack((local, coord), format="csr")
        lo, hi = np.r_[np.ones(tasks), np.full(machines, -highspy.kHighsInf)], np.r_[np.ones(tasks), capacity]
        cost = cost_matrix.T.ravel()
        model = case / "original.mps"
        write_lp(model, a, cost, lo, hi)
        variable_order = np.arange(col.size).reshape(tasks, machines).T.ravel()
        write_lp(case / "machine_order.mps", a[:, variable_order], cost[variable_order], lo, hi)
        np.save(case / "machine_order_to_original.npy", variable_order)
        reference_solution = solve_highs(model)
        if reference_solution.status != "Optimal":
            raise RuntimeError(f"HiGHS could not solve {model}")
        reference = float(cost @ reference_solution.primal)
        metadata = dict(case=case.name, machines=machines, tasks=tasks,
                        assignment_nnz=local.nnz, capacity_nnz=coord.nnz,
                        rho=coord.nnz / a.nnz, reference_objective=reference)
        (case / "structure.json").write_text(json.dumps(metadata, indent=2))
        models = (
            ("task_order", model, a, cost),
            ("machine_order", case / "machine_order.mps", a[:, variable_order], cost[variable_order]),
        )
        for name, path, matrix, ordered_cost in models:
            for mode in ("highs", "global"):
                solution_path = case / f"{name}-{mode}"
                result = solver_sample(mode, args.cupdlpx, path, solution_path,
                                       matrix, ordered_cost, lo, hi, reference, tasks)
                vector_path = solution_path.with_suffix(".npy")
                if name == "machine_order" and vector_path.exists():
                    recovered = np.empty(machines * tasks)
                    recovered[variable_order] = np.load(vector_path)
                    np.save(case / f"{name}-{mode}-recovered.npy", recovered)
                    activities = a @ recovered
                    np.testing.assert_allclose(
                        max(0, np.max(lo - activities), np.max(activities - hi),
                            np.max(-recovered), np.max(recovered - 1)),
                        result["max_primal_violation"], atol=1e-12,
                    )
                solve_rows.append({**metadata, "ordering": name, **result})

        rng = np.random.default_rng(119 + index)
        v = rng.standard_normal((tasks, machines))
        host = simplex(v, np, np.arange(1, machines + 1))
        violation = float(np.maximum(coord @ host.ravel() - capacity, 0).max())
        values, ranks = cp.asarray(v), cp.arange(1, machines + 1)
        methods = {
            "separate": lambda: cp.stack([simplex(row, cp, ranks) for row in values]),
            "batched": lambda: simplex(values, cp, ranks),
        }
        np.savez_compressed(case / "projection.npz", vector=v, projected=host)
        for mode, fn in methods.items():
            for repeat, gpu_ms, wall_ms, result in event_time(fn):
                actual = result.get()
                np.testing.assert_allclose(actual, host, atol=1e-12, rtol=1e-12)
                projection_rows.append({**metadata, "mode": mode, "repeat": repeat,
                                        "cuda_event_ms": gpu_ms, "wall_ms": wall_ms,
                                        "projected_machine_capacity_violation": violation,
                                        "simplex_residual": float(np.max(abs(actual.sum(axis=1) - 1)))})
        print(case.name, flush=True)
    save_csv(output / "gap_solves.csv", solve_rows)
    save_csv(output / "gap_projection.csv", projection_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cupdlpx", type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--layout-cli", type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--gap", type=Path, required=True)
    parser.add_argument("--solve-repeats", type=int, default=3)
    parser.add_argument("--section", choices=("b1", "scan", "gap"))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    if args.section in (None, "b1"):
        b1_solves(args, args.output)
    if args.section in (None, "scan"):
        scan_tests(args.output)
    if args.section in (None, "gap"):
        gap(args, args.output)
