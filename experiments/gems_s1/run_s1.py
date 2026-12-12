"""Benchmark power iteration, offline norm, PC bound, and PC sign certificate."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import highspy
import numpy as np

from check_spectrum import audit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cumulative_lp"))
from benchmark import Solution, original_metrics, production_instance, solve_highs, write_mps


MODES = "ABCD"
FIELDS = (
    "config periods formulation mode run repeat end_to_end_ms api_wall_ms init_ms parse_ms "
    "step_ms pc_guard_ms pc_flags pi_iterations step_reason norm_used eta solver_iterations "
    "status solver_primal solver_dual solver_gap max_primal_violation dual_stationarity "
    "objective reference_objective relative_objective_error relative_certificate_gap passes"
).split()


def call(probe, path, profile, mode, warmups, repeats, limit, log, offline=None, dump=None):
    env = dict(os.environ)
    for key in ("GEMS_OFFLINE_NORM", "GEMS_DUMP"):
        env.pop(key, None)
    env["GEMS_MODE"] = mode
    if offline:
        env["GEMS_OFFLINE_NORM"] = format(offline, ".17g")
    if dump:
        env["GEMS_DUMP"] = str(dump)
    started = perf_counter()
    result = subprocess.run(
        [str(probe), str(path), str(warmups), str(repeats), profile, str(limit)],
        env=env, text=True, capture_output=True, timeout=(limit + 25) * (warmups + repeats) + 40,
    )
    wall = 1e3 * (perf_counter() - started)
    log.with_suffix(".stdout").write_text(result.stdout)
    log.with_suffix(".stderr").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"{result.returncode}: {log} {result.stderr[-2000:]}")
    objects = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    if len(objects) != repeats + 1:
        raise ValueError(f"Wrong number of solves in {log}")
    steps = [line.split(",")[1:] for line in result.stderr.splitlines() if line.startswith("GEMS_S1,")]
    if steps and len(steps) != warmups + repeats:
        raise ValueError(f"Wrong number of step estimates in {log}")
    return objects[0], objects[1:], steps[warmups:] if steps else [None] * repeats, wall


def observe(instance, form, sample, reference):
    start = perf_counter()
    x = None if sample["primal"] is None else np.asarray(sample["primal"])
    y = None if sample["dual"] is None else np.asarray(sample["dual"])
    rc = None if sample["reduced_cost"] is None else np.asarray(sample["reduced_cost"])
    sol = Solution("Optimal" if sample["optimal"] else "Incomplete", x, y, None, sample["iterations"])
    metrics = original_metrics(instance, form, sol)
    observed = metrics["objective"]
    relative_error = None if observed is None or reference is None else abs(observed - reference) / max(1, abs(reference))
    stationarity = None
    if y is not None and rc is not None:
        row_dual = np.r_[y[1:], 0.0] - y if form == "recurrence" else y
        reduced = instance.cost - np.cumsum(row_dual[::-1])[::-1]
        stationarity = float(np.max(np.abs(reduced - rc[:instance.periods])))
    valid = (sample["optimal"] and metrics["max_primal_violation"] is not None
             and metrics["max_primal_violation"] <= 1e-4 and relative_error is not None
             and relative_error <= 1e-6 and metrics["relative_certificate_gap"] is not None
             and metrics["relative_certificate_gap"] <= 1e-6)
    return {
        "status": sample["termination"], "solver_iterations": sample["iterations"],
        "solver_primal": sample["native_primal"], "solver_dual": sample["native_dual"],
        "solver_gap": sample["native_gap"], "max_primal_violation": metrics["max_primal_violation"],
        "dual_stationarity": stationarity, "objective": observed, "reference_objective": reference,
        "relative_objective_error": relative_error,
        "relative_certificate_gap": metrics["relative_certificate_gap"], "passes": valid,
    }, 1e3 * (perf_counter() - start)


def rows_for(args, record, meta, profile, mode, session, warmups, repeats, offline, case, token):
    log = case / f"{mode}-{session}-{token}"
    try:
        setup, result, steps, wall = call(args.probe, record["path"], profile, mode, warmups,
                                          repeats, args.limit, log, offline)
    except subprocess.TimeoutExpired as error:
        log.with_suffix(".stderr").write_text(str(error))
        for repeat in range(repeats):
            yield {**meta, "mode": mode, "run": session, "repeat": token + repeat,
                   "status": "process_timeout", "passes": False}
        return
    for i, (sample, step) in enumerate(zip(result, steps)):
        quality, verify = observe(record["instance"], meta["formulation"], sample, record["optimum"])
        entry = {
            **meta, "mode": mode, "run": session, "repeat": token + i,
            "end_to_end_ms": (wall if session == "cold" else sample["api_wall_ms"]) + verify,
            "api_wall_ms": sample["api_wall_ms"],
            "init_ms": setup["init_ms"] if session == "cold" else None,
            "parse_ms": setup["parse_ms"] if session == "cold" else None, **quality,
        }
        if step:
            _, reason, iterations, norm, eta, elapsed, flags, guard = step
            entry.update(step_reason=reason, pi_iterations=int(iterations), norm_used=float(norm),
                         eta=float(eta), step_ms=float(elapsed), pc_flags=int(flags), pc_guard_ms=float(guard))
        else:
            entry["step_reason"] = "no_initialization_call"
        yield entry


def benchmark_case(args, profile, periods, form, record, writer):
    case = args.output / f"{profile}-t{periods}-{form}"
    case.mkdir()
    dumps = case / "matrices"
    dumps.mkdir()
    meta = dict(config=profile, periods=periods, formulation=form)
    setup, _, steps, _ = call(args.probe, record["path"], profile, "C", 0, 1,
                               args.limit, case / "capture", dump=dumps)
    spectrum = audit(dumps) if (dumps / "norm_input.csr").exists() else {}
    if spectrum and spectrum["pc_max_abs_formula_error"] > 1e-12:
        raise RuntimeError(f"Actual PC formula disagrees with standalone audit for {case}")
    (case / "spectrum.json").write_text(json.dumps({**meta, **setup, **spectrum}, indent=2))
    norm = spectrum.get("sigma1")
    rows = []
    for i in range(args.cold):
        order = MODES[i % len(MODES):] + MODES[:i % len(MODES)]
        for mode in order:
            rows.extend(rows_for(args, record, meta, profile, mode, "cold", 0, 1, norm, case, i))
    for mode in reversed(MODES):
        rows.extend(rows_for(args, record, meta, profile, mode, "warm", args.warmups,
                             args.warm, norm, case, 0))
    writer.writerows(rows)
    passed = sum(r["passes"] for r in rows)
    print(f"{case.name}: {passed}/{len(rows)} accepted, q={spectrum.get('q')}", flush=True)


def guard_checks(args):
    # Balanced recurrence has norm one with PC; this four-edge negative
    # cycle cannot be switched to one sign and has norm 1/sqrt(2) with PC.
    fixture = args.output / "signed_cycle.mps"
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_ = lp.num_row_ = 2
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = [1., 2.], [0., 0.], [1., 1.]
    lp.row_lower_ = lp.row_upper_ = [1., 0.]
    lp.col_names_, lp.row_names_ = ["x0", "x1"], ["r0", "r1"]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = [0, 2, 4]
    lp.a_matrix_.index_ = [0, 1, 0, 1]
    lp.a_matrix_.value_ = [1., 1., 1., -1.]
    if model.passModel(lp) != highspy.HighsStatus.kOk or model.writeModel(str(fixture)) != highspy.HighsStatus.kOk:
        raise RuntimeError("Could not construct signed cycle")
    rows = []
    for config, mode, expected in (
        ("isolated", "C", "pc_bound"), ("isolated", "D", "power_converged"),
        ("no_pc", "C", "power_converged"), ("no_pc", "D", "power_converged"),
    ):
        _, result, steps, _ = call(args.probe, fixture, config, mode, 0, 1, args.limit,
                                  args.output / f"guard-{config}-{mode}")
        sample, step = result[0], steps[0]
        if not sample["optimal"] or not np.allclose(sample["primal"], [.5, .5], atol=1e-7) or step[1] != expected:
            raise RuntimeError(f"Guard failed: {config}, {mode}, {step}")
        rows.append(dict(profile=config, mode=mode, reason=step[1], power_iterations=int(step[2]),
                         norm_used=float(step[3]), eta=float(step[4])))
    (args.output / "guards.json").write_text(json.dumps(rows, indent=2))


def run(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    guard_checks(args)
    with (args.output / "timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for periods in args.periods:
            instance = production_instance(periods, 11)
            forms = args.forms
            mats = {}
            for form in set(forms) | {"recurrence"}:
                path = args.output / f"t{periods}-{form}.mps"
                features = write_mps(instance, form, path)
                (path.with_suffix(".json")).write_text(json.dumps(features))
                mats[form] = path
            ref = solve_highs(mats["recurrence"])
            optimum = original_metrics(instance, "recurrence", ref)["objective"] if ref.status == "Optimal" else None
            if optimum is None:
                raise RuntimeError(f"HiGHS failed to establish reference at T={periods}")
            for profile in args.profiles:
                for form in forms:
                    benchmark_case(args, profile, periods, form,
                                   dict(instance=instance, path=mats[form], optimum=optimum), writer)
                    stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--periods", nargs="+", type=int, default=[64, 256, 512])
    parser.add_argument("--forms", choices=("explicit", "recurrence"), nargs="+",
                        default=["explicit", "recurrence"])
    parser.add_argument("--profiles", choices=("isolated", "default"), nargs="+", default=["isolated", "default"])
    parser.add_argument("--cold", type=int, default=3)
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--limit", type=float, default=20)
    run(parser.parse_args())
