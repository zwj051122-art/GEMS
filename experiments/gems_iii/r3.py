"""Guarded selection and matched portfolio tests for cumulative LPs."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import sparse

from lp import LP, quality, read_mps, write_mps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_s1"))
from run_s1 import call, production_instance, solve_highs


CANDIDATES = {
    "explicit_cumulative_csr_power_iteration": ("explicit", "csr", "A"),
    "recurrence_csr_power_iteration": ("recurrence", "csr", "A"),
    "explicit_cumulative_scan_power_iteration": ("explicit", "scan", "A"),
    "recurrence_csr_sc1_sign_certificate": ("recurrence", "csr", "D"),
    "explicit_cumulative_scan_sc1_sign_certificate": ("explicit", "scan", "D"),
    "original_csr_power_iteration": ("original", "csr", "A"),
}


@dataclass
class Cumulative:
    periods: int
    original_form: str
    cost: np.ndarray
    production_lo: np.ndarray
    production_hi: np.ndarray
    cumulative_lo: np.ndarray
    cumulative_hi: np.ndarray
    offset: float


def recognize(lp):
    t, n = lp.a.shape
    if t < 1 or not all(np.isfinite(v).all() for v in (lp.cost, lp.lo, lp.hi, lp.row_lo, lp.row_hi)):
        return None
    if n == t:
        matrix = lp.a
        if (not np.array_equal(np.diff(matrix.indptr), np.arange(1, t+1))
                or not np.all(matrix.data == 1)):
            return None
        prefix = np.arange(t)
        for row in range(t):
            if not np.array_equal(matrix.indices[matrix.indptr[row]:matrix.indptr[row+1]], prefix[:row+1]):
                return None
        return Cumulative(t, "explicit", lp.cost, lp.lo, lp.hi, lp.row_lo, lp.row_hi, lp.offset)
    if n == 2*t and not np.any(lp.cost[t:]) and not np.any(lp.row_lo) and not np.any(lp.row_hi):
        identity, increments = lp.a[:, :t], lp.a[:, t:]
        if (identity + sparse.eye(t, format="csr")).nnz == 0 and (
                increments - differences(t)).nnz == 0:
            return Cumulative(t, "recurrence", lp.cost[:t], lp.lo[:t], lp.hi[:t], lp.lo[t:], lp.hi[t:], lp.offset)
    return None


def differences(t):
    return sparse.diags((-np.ones(t-1), np.ones(t)), (-1, 0), format="csr")


def materialize(model, form):
    t = model.periods
    if form == "recurrence":
        a = sparse.hstack((-sparse.eye(t, format="csr"), differences(t)), format="csr")
        return LP(a, np.r_[model.cost, np.zeros(t)],
                  np.r_[model.production_lo, model.cumulative_lo],
                  np.r_[model.production_hi, model.cumulative_hi], np.zeros(t), np.zeros(t), model.offset)
    ptr = np.r_[0, np.cumsum(np.arange(1, t+1))].astype(np.int32)
    indices = np.concatenate([np.arange(i+1, dtype=np.int32) for i in range(t)])
    a = sparse.csr_matrix((np.ones(len(indices)), indices, ptr), shape=(t, t))
    return LP(a, model.cost, model.production_lo, model.production_hi,
              model.cumulative_lo, model.cumulative_hi, model.offset)


def recover(result, original_form, from_form, periods):
    if original_form == from_form or from_form == "original" or result["primal"] is None or result["dual"] is None:
        return result
    x = np.asarray(result["primal"])[:periods]
    y = np.asarray(result["dual"])
    reported = np.asarray(result["reduced_cost"])
    if from_form == "recurrence":
        return dict(result, primal=x, dual=np.r_[y[1:], 0.0] - y, reduced_cost=reported[:periods])
    return dict(result, primal=np.r_[x, np.cumsum(x)],
                dual=-np.cumsum(y[::-1])[::-1], reduced_cost=np.r_[reported, y])


def registry(path):
    book = json.loads(path.read_text(encoding="utf-8"))
    return next(r["policy"] for r in book["entries"] if r["rule_id"] == "GEMS-R3")


def choose(model, hardware, rules):
    if model is None:
        return rules["fallback"], "unrecognized_matrix_or_bounds"
    if rules["hardware_token"] not in hardware:
        return rules["fallback"], "uncalibrated_hardware"
    if not rules["periods_min"] <= model.periods <= rules["periods_max"]:
        return rules["fallback"], "outside_measured_period_range"
    return rules["selected"], "verified_cumulative_equivalence"


def set_backend(backend):
    for key in ("GEMS_R2_SCAN", "GEMS_R2_CHECK", "GEMS_B2_COORD"):
        os.environ.pop(key, None)
    if backend == "scan":
        os.environ["GEMS_R2_SCAN"] = "1"


def solve_candidate(args, lp, model, candidate_name, path, reference, directory, session,
                    warmups, repeats, limit):
    form, backend, init = CANDIDATES[candidate_name]
    set_backend(backend)
    log = directory / f"{candidate_name}-{session}"
    setup, result, steps, elapsed = call(args.probe, path, "isolated", init, warmups, repeats,
                                         limit, log)
    telemetry = [line.split(",")[1] for line in log.with_suffix(".stderr").read_text().splitlines()
                 if line.startswith("GEMS_R2,")]
    if len(telemetry) != repeats + warmups or any(actual != backend for actual in telemetry):
        raise ValueError(f"Unexpected backend for {log}: {telemetry}")
    rows = []
    recovered = []
    for replicate, (raw, step) in enumerate(zip(result, steps)):
        begin = perf_counter()
        original_form = "original" if model is None else model.original_form
        solution = recover(raw, original_form, form, 0 if model is None else model.periods)
        check = quality(lp, solution, reference)
        verify_ms = 1000 * (perf_counter() - begin)
        if solution["primal"] is not None:
            recovered.append(np.asarray(solution["primal"]))
        rows.append(dict(
            candidate=candidate_name, formulation=form, backend=backend,
            initializer="sc1_guarded_sign_certificate" if init == "D" else "original_power_iteration",
            session=session, repeat=replicate, active_step_path=step[1] if step else "none",
            pi_iterations=int(step[2]) if step else None, eta=float(step[4]) if step else None,
            iterations=raw["iterations"], status=raw["termination"],
            end_to_end_ms=(elapsed if session == "cold" else raw["api_wall_ms"]) + verify_ms,
            solve_ms=raw["api_wall_ms"], **check,
        ))
    if recovered:
        np.save(directory / f"{candidate_name}-{session}-recovered.npy", np.asarray(recovered))
    return rows


def auto(args, source, directory, reference=None, test_limit=None):
    directory.mkdir()
    start = perf_counter()
    lp = read_mps(source)
    model = recognize(lp)
    selected, reason = choose(model, args.hardware, args.rules)
    planning_ms = 1000 * (perf_counter() - start)
    initial = selected
    path = source
    form = CANDIDATES[selected][0]
    materialization_ms = 0.
    if model is not None and form not in ("original", model.original_form):
        before_write = perf_counter()
        path = directory / f"{form}.mps"
        write_mps(materialize(model, form), path)
        materialization_ms = 1000 * (perf_counter() - before_write)
    failure = None
    try:
        row = solve_candidate(args, lp, model, selected, path, reference, directory, "cold",
                              0, 1, test_limit if test_limit is not None else args.limit)[0]
        if not row["passes"]:
            failure = f"original_verification_rejected:{row['status']}"
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        failure = type(error).__name__
        if selected == args.rules["fallback"]:
            raise
    if failure and selected != args.rules["fallback"]:
        (directory / "fallback.json").write_text(json.dumps({"initial": initial, "reason": failure}))
        selected = args.rules["fallback"]
        row = solve_candidate(args, lp, model, selected, source, reference, directory, "cold", 0, 1, args.limit)[0]
    return dict(chosen=initial, final_candidate=selected, reason=reason, failure=failure,
                original_form=model.original_form if model is not None else "unrecognized",
                periods=None if model is None else model.periods,
                auto_end_to_end_ms=(perf_counter() - start) * 1000, planning_ms=planning_ms,
                materialization_ms=materialization_ms, **row)


def stock(periods, seed):
    inst = production_instance(periods, seed)
    total = np.cumsum(inst.demand)
    return Cumulative(periods, "explicit", inst.cost, np.zeros(periods), inst.capacity,
                      total, total+inst.storage, 0.)


def suite_case(args, directory, size, seed, form, kind):
    source = directory / "original.mps"
    if kind == "repeat_4096":
        source = (args.s1 / "large/t4096-explicit.mps").resolve(strict=True)
    else:
        lp = materialize(stock(size, seed), form)
        if kind == "permuted_negative_control":
            rng = np.random.default_rng(seed)
            row, col = rng.permutation(size), rng.permutation(size)
            lp = LP(lp.a[row][:, col].tocsr(), lp.cost[col], lp.lo[col], lp.hi[col],
                    lp.row_lo[row], lp.row_hi[row], lp.offset)
        write_mps(lp, source)
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    lp = read_mps(source)
    model = recognize(lp)
    if (model is None) != (kind == "permuted_negative_control"):
        raise RuntimeError(f"Recognition disagrees with constructed form: {source}")
    paths = {"original": source}
    if model is not None:
        paths[model.original_form] = source
        alternate = "explicit" if model.original_form == "recurrence" else "recurrence"
        paths[alternate] = directory / f"{alternate}.mps"
        write_mps(materialize(model, alternate), paths[alternate])
    ref_path = paths.get("recurrence", source)
    result = solve_highs(ref_path)
    if result.status != "Optimal":
        raise RuntimeError(f"No independent reference: {source}")
    if model is None:
        reference = float(lp.cost @ result.primal + lp.offset)
    else:
        reference = float(model.cost @ result.primal[:size] + model.offset)
    (directory / "input.json").write_text(json.dumps({"input": str(source), "sha256": digest,
                                                       "seed": seed, "reference": reference}, indent=2))
    decision = auto(args, source, directory / "auto", reference)
    modes = ["original_csr_power_iteration"] if model is None else list(CANDIDATES)[:-1]
    portfolio = []
    for name in modes:
        target = paths[CANDIDATES[name][0]]
        portfolio.extend(solve_candidate(args, lp, model, name, target, reference, directory,
                                         "cold", 0, 1, args.limit))
        portfolio.extend(solve_candidate(args, lp, model, name, target, reference, directory,
                                         "warm", 1, args.warm, args.limit))
    return decision, portfolio


def suite(args):
    sizes = ((64, 773, "explicit", "new_seed"), (192, 311, "recurrence", "new_seed"),
             (384, 287, "explicit", "new_seed"), (1024, 521, "explicit", "new_seed"),
             (4096, 11, "explicit", "repeat_4096"), (128, 719, "explicit", "permuted_negative_control"))
    if args.smoke:
        sizes = (sizes[0], sizes[1], sizes[-1])
    with (args.output / "decisions.csv").open("w", newline="") as d, (
            args.output / "portfolio.csv").open("w", newline="") as p:
        dw = pw = None
        for size, seed, form, kind in sizes:
            key = f"{kind}-{size}-{form}"
            directory = args.output / key
            directory.mkdir()
            decision, portfolio = suite_case(args, directory, size, seed, form, kind)
            if dw is None:
                dw = csv.DictWriter(d, ["case"] + list(decision))
                pw = csv.DictWriter(p, ["case", "input_periods"] + list(portfolio[0]))
                dw.writeheader()
                pw.writeheader()
            dw.writerow(dict(case=key, **decision))
            pw.writerows(dict(case=key, input_periods=size, **row) for row in portfolio)
            print(f"{key}: selected {decision['final_candidate']}, "
                  f"{sum(r['passes'] for r in portfolio)}/{len(portfolio)} comparison runs accepted", flush=True)
            p.flush()
            d.flush()
            if not (decision["passes"] and all(r["passes"] for r in portfolio)):
                raise ValueError(f"{key}: verification failed")
    path = args.output / "new_seed-64-explicit/original.mps"
    retry = auto(args, path, args.output / "failed-selection-control", test_limit=.001)
    if not (retry["passes"] and retry["failure"] and retry["final_candidate"] == args.rules["fallback"]):
        raise RuntimeError("Failed-selection fallback was not exercised")
    (args.output / "fallback_test.json").write_text(json.dumps(retry, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--s1", type=Path)
    parser.add_argument("--input", type=lambda x: Path(x).resolve(strict=True))
    parser.add_argument("--hardware")
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--limit", type=float, default=90)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rules", type=Path,
                        default=Path(__file__).resolve().parents[2] / "rulebook" / "gems-v0.1.json")
    args = parser.parse_args()
    args.rules = registry(args.rules)
    if not args.hardware:
        args.hardware = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=name",
                                                 "--format=csv,noheader"], text=True).strip()
    if args.input:
        record = auto(args, args.input, args.output.resolve())
        (args.output / "decision.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record, indent=2))
        if not record["passes"]:
            raise SystemExit("Original-model verification failed")
    elif args.s1:
        args.output.mkdir(parents=True)
        suite(args)
    else:
        parser.error("provide --input for a model or --s1 for the comparison suite")
