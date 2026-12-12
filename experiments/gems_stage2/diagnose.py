"""Measure the unmodified cuPDLPx CLI and a persistent native API process."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cumulative_lp"))
from benchmark import (Solution, original_metrics, production_instance,
                       solve_cupdlpx, solve_highs, write_mps)


def native(probe, model, warmups, repeats):
    start = perf_counter()
    process = subprocess.run(
        [str(probe), str(model), str(warmups), str(repeats), "0"], check=True,
        capture_output=True, text=True, timeout=600,
    )
    wall = 1000 * (perf_counter() - start)
    objects = [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]
    if len(objects) != repeats + 1:
        raise RuntimeError(process.stdout)
    return objects[0], objects[1:], wall


def check(instance, form, solution, reference):
    recovery = perf_counter()
    recovered = (solution.primal[:instance.periods].copy()
                 if solution.primal is not None else None)
    recovery_ms = 1000 * (perf_counter() - recovery)
    validation = perf_counter()
    metrics = original_metrics(instance, form, solution)
    objective = float(instance.cost @ recovered) if recovered is not None else None
    error = abs(objective - reference) / max(1.0, abs(reference)) if objective is not None else None
    valid = (solution.status.lower() == "optimal" and metrics["max_primal_violation"] <= 1e-4
             and error <= 1e-6 and metrics["relative_certificate_gap"] <= 1e-6)
    return {
        "recovery_ms": recovery_ms,
        "validation_ms": 1000 * (perf_counter() - validation),
        "status": solution.status, "iterations": solution.iterations, "passes": valid,
        "relative_objective_error": error, **metrics,
    }, recovered


def save(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def measure(args):
    output = args.output.resolve()
    output.mkdir(parents=True)
    results = []
    for periods in (64, 256, 512):
        instance = production_instance(periods, 11)
        work = output / f"t{periods}"
        work.mkdir()
        models = {}
        for form in ("explicit", "recurrence"):
            model = work / f"{form}.mps"
            features = write_mps(instance, form, model)
            (work / f"{form}.json").write_text(json.dumps(features, indent=2))
            models[form] = model
        reference = original_metrics(instance, "explicit", solve_highs(models["explicit"]))["objective"]
        for form, model in models.items():
            row = {"periods": periods, "form": form}
            for repeat in range(-args.warmups, args.repeats):
                started = perf_counter()
                solution = solve_cupdlpx(args.cupdlpx, model, work / f"{form}-cli-{repeat:+d}")
                wall = 1000 * (perf_counter() - started)
                quality, x = check(instance, form, solution, reference)
                if repeat >= 0:
                    results.append({
                        **row, "mode": "cli_cold", "repeat": repeat,
                        "end_to_end_ms": wall + quality["recovery_ms"] + quality["validation_ms"],
                        "init_ms": None, "parse_ms": None, "api_wall_ms": None,
                        "legacy_runtime_ms": None if solution.solver_seconds is None else 1000 * solution.solver_seconds,
                        "presolve_reported_ms": 0.0, **quality,
                    })
                    if x is not None:
                        np.save(work / f"{form}-cli-{repeat:+d}" / "recovered.npy", x)

            for mode in ("native_cold", "native_warm"):
                records = []
                if mode == "native_warm":
                    setup, samples, _ = native(args.probe, model, args.warmups, args.repeats)
                    records.extend((setup, sample, None) for sample in samples)
                    (work / f"{form}-warm-setup.json").write_text(json.dumps(setup))
                else:
                    for repeat in range(-args.warmups, args.repeats):
                        setup, samples, wall = native(args.probe, model, 0, 1)
                        if repeat >= 0:
                            records.append((setup, samples[0], wall))
                recovered = []
                raw_path = work / f"{form}-{mode}.jsonl"
                with raw_path.open("w") as raw:
                    for repeat, (setup, sample, wall) in enumerate(records):
                        raw.write(json.dumps({**setup, **sample, "sample": repeat}) + "\n")
                        quality, x = check(instance, form, Solution(
                            "Optimal" if sample["optimal"] else "Failed",
                            np.asarray(sample["primal"]) if sample["primal"] is not None else None,
                            np.asarray(sample["dual"]) if sample["dual"] is not None else None,
                            None, sample["iterations"],
                        ), reference)
                        recovered.append(x if x is not None else np.full(periods, np.nan))
                        results.append({
                            **row, "mode": mode, "repeat": repeat,
                            "end_to_end_ms": (wall + quality["recovery_ms"] + quality["validation_ms"]
                                              if wall is not None else None),
                            "init_ms": setup["init_ms"] if mode == "native_cold" else None,
                            "parse_ms": setup["parse_ms"] if mode == "native_cold" else None,
                            **{k: sample[k] for k in ("api_wall_ms", "legacy_runtime_ms", "presolve_reported_ms")},
                            **quality,
                        })
                np.save(work / f"{form}-{mode}-recovered.npy", np.asarray(recovered))
            with (output / "timings.csv").open("w", newline="") as stream:
                save(results, stream)
            print(periods, form, sum(r["passes"] for r in results), "/", len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cupdlpx", type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    measure(parser.parse_args())
