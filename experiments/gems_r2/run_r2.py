"""Compare cumulative LP products and full cuPDLPx solves on matched inputs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_s1"))
from run_s1 import (FIELDS, call, original_metrics, production_instance, rows_for,
                    solve_highs)


MODES = {
    "A": ("explicit", "csr", "A"),
    "B": ("recurrence", "csr", "A"),
    "C": ("explicit", "scan", "A"),
    "D": ("recurrence", "csr", "D"),
    "E": ("explicit", "scan", "D"),
}


def inputs(args, periods):
    cohort = "main" if periods in (64, 256, 512) else "medium" if periods in (128, 1024) else "large"
    return {form: (args.s1 / cohort / f"t{periods}-{form}.mps").resolve(strict=True)
            for form in ("explicit", "recurrence")}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scan_switch(enabled, check=False):
    for name, state in (("GEMS_R2_SCAN", enabled), ("GEMS_R2_CHECK", check)):
        if state:
            os.environ[name] = "1"
        else:
            os.environ.pop(name, None)


def actual_path(log, expected):
    entries = [line.split(",")[1:] for line in log.read_text().splitlines() if line.startswith("GEMS_R2,")]
    if not entries or any(row[0] != expected for row in entries):
        raise ValueError(f"{log}: expected {expected}, saw {entries}")
    return int(entries[-1][1])


def demonstrate(args, periods, model, case, check_writer):
    scan_switch(True, check=True)
    log = case / "check"
    _, samples, _, _ = call(args.probe, model, "isolated", "D", 0, 1, args.limit, log)
    scratch = actual_path(log.with_suffix(".stderr"), "scan")
    if not samples[0]["optimal"]:
        raise ValueError(f"Scan verification solve did not converge for {model}")
    checks = [line.split(",")[1:] for line in log.with_suffix(".stderr").read_text().splitlines()
              if line.startswith("GEMS_R2_CHECK,")]
    if {r[0] for r in checks} != {"Ax", "ATx"} or any(float(r[2]) > 1 for r in checks):
        raise ValueError(f"Incomplete operator verification: {model}")
    for direction, error, ratio, csr_us, scan_us in checks:
        check_writer.writerow(dict(periods=periods, direction=direction, max_abs_error=error,
                                   tolerance_fraction=ratio, csr_us=csr_us, scan_us=scan_us,
                                   scan_scratch_bytes=scratch))


def measure(args, periods, model, candidate, repeat, session, case):
    form, backend, initializer = MODES[candidate]
    scan_switch(backend == "scan")
    warmups, samples = (0, 1) if session == "cold" else (args.warmups, args.warm)
    key = dict(config="isolated", periods=periods, formulation=form)
    record = model[form]
    prefix = f"r2-{candidate}"
    directory = case / prefix
    directory.mkdir(exist_ok=True)
    result = list(rows_for(args, record, key, "isolated", initializer, session,
                           warmups, samples, None, directory, repeat))
    stderr = directory / f"{initializer}-{session}-{repeat}.stderr"
    if any(row["status"] == "process_timeout" for row in result):
        scratch = None
    else:
        scratch = actual_path(stderr, backend)
        if initializer == "D" and any(r["step_reason"] != "pc_sign_certificate" for r in result):
            raise RuntimeError(f"Certificate failed to activate in {stderr}")
    return [dict(row, r2_mode=candidate, backend=backend, scan_scratch_bytes=scratch)
            for row in result]


def run(args):
    args.output.mkdir(parents=True)
    args.output = args.output.resolve()
    timings = FIELDS + ["r2_mode", "backend", "scan_scratch_bytes"]
    check_fields = ("periods direction max_abs_error tolerance_fraction csr_us scan_us scan_scratch_bytes").split()
    with (args.output / "solves.csv").open("w", newline="") as t, (
            args.output / "operators.csv").open("w", newline="") as a:
        timing_writer, check_writer = csv.DictWriter(t, timings), csv.DictWriter(a, check_fields)
        timing_writer.writeheader()
        check_writer.writeheader()
        for periods in args.periods:
            case = args.output / f"t{periods}"
            case.mkdir()
            instance = production_instance(periods, 11)
            forms = inputs(args, periods)
            reference = solve_highs(forms["recurrence"])
            optimum = original_metrics(instance, "recurrence", reference)["objective"]
            if reference.status != "Optimal" or optimum is None:
                raise RuntimeError(f"No reference optimum for T={periods}")
            models = {form: dict(instance=instance, path=path, optimum=optimum)
                      for form, path in forms.items()}
            (case / "inputs.json").write_text(json.dumps(
                {form: dict(file=str(path), sha256=sha256(path)) for form, path in forms.items()}, indent=2))
            if periods == args.periods[0]:
                scan_switch(True)
                fallback_log = case / "fallback"
                _, samples, _, _ = call(args.probe, forms["recurrence"], "isolated", "D", 0, 1,
                                         args.limit, fallback_log)
                actual_path(fallback_log.with_suffix(".stderr"), "fallback")
                if not samples[0]["optimal"]:
                    raise RuntimeError("Fallback did not complete")
            demonstrate(args, periods, forms["explicit"], case, check_writer)
            a.flush()
            results = []
            order = list(MODES)
            for repeat in range(args.cold):
                for mode in order[repeat:] + order[:repeat]:
                    results.extend(measure(args, periods, models, mode, repeat, "cold", case))
            for mode in reversed(order):
                results.extend(measure(args, periods, models, mode, 0, "warm", case))
            timing_writer.writerows(results)
            t.flush()
            print(f"T={periods}: {sum(r['passes'] for r in results)}/{len(results)} accepted", flush=True)
    scan_switch(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1", type=Path, required=True)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--periods", nargs="+", type=int, default=[64, 256, 512])
    parser.add_argument("--cold", type=int, default=3)
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--limit", type=float, default=25)
    run(parser.parse_args())
