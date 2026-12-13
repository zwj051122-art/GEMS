"""Measure the cost of legal LP reformulations against matched native controls."""

import argparse
import csv
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parents[1]
for directory in ("gems_s1", "gems_iii", "gems_iv"):
    sys.path.insert(0, str(HERE / directory))
from benchmarks import inventory_case, network_case, network_candidate, network_structure
from benchmarks import scenario_case, scenario_candidate, scenario_structure
from b3_decision import observed_decomposition, features as coupling_features
from lp import quality, read_mps, write_mps
from r3 import materialize as cumulative_model
from robustness import block_case
from rules import compare_orders, ordered, recover_blocks, scatter, take
from run_s1 import call
from runtime import highs_solve
from sc1 import balanced


@dataclass
class Workload:
    name: str
    family: str
    seed: int
    blocks: int
    split: str
    lp: object = None
    source: Path | None = None
    objective: float | None = None


def workloads(args):
    seeds = (1709, 3251, 7933, 10039)
    if args.smoke:
        seeds = seeds[:1]
    for seed in seeds:
        split = "train" if seed in seeds[:2] else "holdout"
        for family, gen, sizes in (
            ("network", network_case, ((16, 3), (32, 4), (64, 6))),
            ("inventory", inventory_case, ((64,), (192,), (512,))),
            ("scenario", scenario_case, ((16, 3), (32, 5), (48, 8))),
        ):
            for size in sizes[:1] if args.smoke else sizes:
                case = gen(*size, seed)
                lp = case.lp
                if seed == 10039 and family in ("network", "scenario"):
                    rows = np.random.default_rng(seed).permutation(lp.a.shape[0])
                    lp = take(lp, rows, np.arange(lp.a.shape[1]))
                yield Workload(case.name, family, seed, case.metadata["blocks"], split, lp,
                               objective=case.known_objective)
        for periods in ((64,) if args.smoke else (64, 512)):
            case = inventory_case(periods, seed)
            lp = cumulative_model(ordered(case.lp).model, "recurrence")
            yield Workload(f"recurrence-t{periods}-s{seed}", "recurrence", seed, 1, split, lp)
    if not args.smoke and args.large:
        for periods in (1024, 2048, 4096):
            path = args.large / f"t{periods}-explicit.mps"
            if path.is_file():
                yield Workload(f"archived-t{periods}", "inventory", 11, 1, "scale", source=path.resolve())
            else:
                case = inventory_case(periods, 11)
                yield Workload(f"generated-t{periods}", "inventory", 11, 1, "scale", lp=case.lp)


ROUTES = dict(
    base=("r2", "csr", "A"), coupled_base=("coupled", "csr", "A"),
    SC1=("r2", "csr", None), B3=("coupled", "fused", "A"),
    R3=("r2", "csr", "A"), R3_SC1=("r2", "csr", "D"), SCAN=("r2", "scan", "A"),
    NET1=("r2", "csr", "A"), NA1=("r2", "csr", "A"),
)


def routes(case):
    if case.split == "scale":
        return ("base", "R3", "R3_SC1", "SCAN")
    return {"network": ("base", "coupled_base", "SC1", "B3", "NET1"),
            "scenario": ("base", "coupled_base", "SC1", "B3", "NA1"),
            "inventory": ("base", "SC1", "R3", "R3_SC1", "SCAN"),
            "recurrence": ("base", "SC1")}[case.family]


def analyze(lp, route, blocks):
    if route == "SC1":
        values = lp.a.data
        return ("D" if np.all(values > 0) or balanced(lp.a) is not None else "C"
                ) if len(values) and np.isfinite(values).all() else None
    if route == "NET1":
        return network_structure(lp)
    if route == "NA1":
        return scenario_structure(lp)
    if route == "B3":
        coupling, rows = observed_decomposition(lp.a, blocks)
        if not 0 < len(rows) < lp.a.shape[0]:
            return None
        stats = coupling_features(coupling, blocks, lp.a.shape[1] // blocks)
        return np.asarray(rows), stats["max_coupling_row_nnz"]
    if route in ("R3", "R3_SC1", "SCAN"):
        block = ordered(lp)
        return block if block is not None and block.model.original_form == "explicit" else None
    return True


def reform(lp, route, detection):
    """Build the new operator and return its original-coordinate solution map."""
    if route in ("NET1", "NA1"):
        candidate = (network_candidate if route == "NET1" else scenario_candidate)(lp, detection)
        if candidate is None:
            return None
        return candidate.lp, candidate.recover, None
    if route == "B3":
        coupling = detection[0]
        m, n = lp.a.shape
        local = np.setdiff1d(np.arange(m), coupling, assume_unique=True)
        rows = np.r_[local, coupling]
        if not np.array_equal(np.sort(rows), np.arange(m)):
            return None
        candidate = take(lp, rows, np.arange(n)) if np.any(rows != np.arange(m)) else lp
        return candidate, lambda result: dict(result, dual=scatter(result["dual"], rows)), len(local)
    if route in ("R3", "R3_SC1", "SCAN"):
        form = "explicit" if route == "SCAN" else "recurrence"
        if form == "explicit" and all(np.array_equal(i, np.arange(len(i))) for i in (detection.rows, detection.columns)):
            return lp, lambda result: result, None
        return (cumulative_model(detection.model, form),
                lambda result: recover_blocks(result, (detection,), form, lp.a.shape), None)
    return lp, lambda result: result, None


def elapsed(function, *args):
    start = perf_counter()
    result = function(*args)
    return result, 1000*(perf_counter()-start)


def verify(original, raw, recover, reference):
    restored, recovery_ms = elapsed(recover, raw)
    check, verify_ms = elapsed(quality, original, restored, reference)
    return dict(primal_recovery_ms=recovery_ms, solution_verify_ms=verify_ms, **check)


def native(args, lp, route, mps, prepared, log, reference, limit, warm):
    candidate, recover, local_rows, requested = prepared
    library, backend, default_mode = ROUTES[route]
    mode = requested or default_mode
    probe = args.probe if library == "r2" else args.coupled_probe
    for key in tuple(os.environ):
        if key.startswith("GEMS_"):
            os.environ.pop(key)
    if backend == "scan":
        os.environ["GEMS_R2_SCAN"] = "1"
    if backend == "fused":
        os.environ.update(GEMS_B2_COORD="fused", GEMS_B2_LOCAL_ROWS=str(local_rows))
    setup, results, steps, wall = call(probe, mps, "isolated", mode, int(warm), 2 if warm else 1, limit, log)
    telemetry = log.with_suffix(".stderr").read_text()
    marker = f"GEMS_B2_COORD,fused,{local_rows}" if backend == "fused" else f"GEMS_R2,{backend},"
    if sum(line.startswith(marker) for line in telemetry.splitlines()) != len(results)+int(warm):
        raise ValueError(f"Requested operator backend missing from {log}")
    for i, (raw, step) in enumerate(zip(results, steps)):
        stats = verify(lp, raw, recover, reference)
        if step is None:
            raise ValueError(f"Initialization telemetry missing in {log}")
        if mode in ("C", "D") and step[1] != {"C": "pc_bound", "D": "pc_sign_certificate"}[mode]:
            raise ValueError(f"Unexpected native certificate route {step[1]} in {log}")
        yield dict(session="warm" if warm else "cold", repeat=i if warm else int(log.name.rsplit("-", 1)[1]),
                   route=route, backend=backend, initializer=requested or default_mode, limit_s=limit,
                   native_ms=raw["api_wall_ms"] if warm else wall, api_ms=raw["api_wall_ms"],
                   context_ms=None if warm else setup["init_ms"], native_parse_ms=None if warm else setup["parse_ms"],
                   step_ms=float(step[5]), pc_guard_ms=float(step[7]), pi_iterations=int(step[2]), step_path=step[1],
                   iterations=raw["iterations"], status=raw["termination"], censored=raw["termination"]==5, **stats)


def append(path, data):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(data[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(data)


def measure_workload(args, case, directory):
    directory.mkdir()
    original = case.source or (directory / "original.mps").resolve()
    if case.source is None:
        write_mps(case.lp, original)
    lp, host_parse_ms = elapsed(read_mps, original)
    detected = ordered(lp) if case.family in ("inventory", "recurrence") else None
    reference_candidate = cumulative_model(detected.model, "recurrence") if detected else lp
    raw = highs_solve(reference_candidate, 30.)
    if not raw["optimal"]:
        raise ValueError(f"HiGHS failed reference for {case.name}")
    ref = float(reference_candidate.cost @ np.asarray(raw["primal"]) + lp.offset)
    if case.objective is not None and not np.isclose(ref, case.objective, atol=1e-7, rtol=1e-9):
        raise ValueError(f"Reference and known KKT objective disagree for {case.name}")
    with original.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = dict(case=case.name, family=case.family, seed=case.seed, split=case.split, blocks=case.blocks,
                rows=lp.a.shape[0], cols=lp.a.shape[1], nnz=lp.a.nnz,
                max_row_nnz=int(np.diff(lp.a.indptr).max()), host_parse_ms=host_parse_ms, source_sha256=sha)
    if case.split != "scale":
        cpu, cpu_ms = elapsed(highs_solve, lp, args.limit)
        stats = verify(lp, cpu, lambda result: result, ref)
        append(args.output / "cpu.csv", [dict(**meta, cpu_ms=cpu_ms, **stats)])
    records, plans = [], {}
    for route in routes(case):
        measurements = []
        for _ in range(1 if case.split == "scale" else 5):
            evidence, detection_ms = elapsed(analyze, lp, route, case.blocks)
            if evidence is None:
                raise ValueError(f"Expected {route} eligibility for {case.name}")
            prepared, reform_ms = elapsed(reform, lp, route, evidence)
            if prepared is None:
                raise ValueError(f"The {route} construction guard rejected {case.name}")
            measurements.append((detection_ms, reform_ms))
        candidate = prepared[0]
        path = original if candidate is lp else (directory / f"{route}.mps").resolve()
        write_ms = 0.
        if candidate is not lp:
            _, write_ms = elapsed(write_mps, candidate, path)
        analysis_ms, reform_ms = map(median, zip(*measurements))
        if route in ("base", "coupled_base"):
            analysis_ms = reform_ms = 0.
        phases = dict(rule_analysis_ms=analysis_ms, reform_ms=reform_ms, export_ms=write_ms,
                      out_rows=candidate.a.shape[0], out_cols=candidate.a.shape[1], out_nnz=candidate.a.nnz,
                      layout_rows_reordered=bool(route == "B3" and candidate is not lp),
                      max_coupling_row_nnz=evidence[1] if route == "B3" else 0)
        plans[route] = path, (*prepared, evidence if route == "SC1" else None), phases
    limit = args.large_limit if case.split == "scale" else args.limit
    rng = np.random.default_rng(case.seed + meta["rows"])
    cold_count = 1 if args.smoke or case.split == "scale" else 2
    for rep in range(cold_count):
        for route in rng.permutation(list(plans)):
            target, prepared, phases = plans[route]
            results = native(args, lp, route, target, prepared, directory / f"{route}-cold-{rep}", ref, limit, False)
            records.extend(dict(**meta, **phases, **r) for r in results)
    if case.split != "scale":
        for route in rng.permutation(list(plans)):
            target, prepared, phases = plans[route]
            results = native(args, lp, route, target, prepared, directory / f"{route}-warm", ref, limit, True)
            records.extend(dict(**meta, **phases, **r) for r in results)
    append(args.output / "trials.csv", records)
    if any(not r["passes"] and not r["censored"] for r in records):
        raise RuntimeError(f"A result for {case.name} failed a non-time-limit correctness check")
    print(f"{case.name}: {sum(r['passes'] for r in records)}/{len(records)} verified", flush=True)


def controls(args):
    orders, rejected = [], []
    for sizes in ((32, 64), (96, 192, 256), (128, 256, 384, 512)):
        for seed in (71, 801):
            lp = block_case(sizes, seed)
            for i in range(3):
                r = compare_orders(lp)
                if not r["compatible"]:
                    raise ValueError("Compatible order control failed")
                orders.append(dict(periods="/".join(map(str,sizes)), seed=seed, repeat=i, **r))
    stock = inventory_case(192, 7933).lp
    damaged = stock.a.copy()
    damaged.data[-1] += 1e-6
    bad = replace(stock, a=damaged)
    for rule, model, blocks in (("R3", bad, 1), ("NET1", stock, 1), ("NA1", stock, 1), ("B3", stock, 192)):
        # A nonempty triangular prefix connects many columns, so use a true diagonal for B3.
        if rule == "B3":
            model = replace(model, a=sparse.eye(model.a.shape[0], format="csr"))
        seen, ms = elapsed(analyze, model, rule, blocks)
        if seen is not None:
            raise ValueError(f"Negative control passed {rule}")
        rejected.append(dict(rule=rule, rejected=True, analysis_ms=ms))
    append(args.output / "orders.csv", orders)
    append(args.output / "guards.csv", rejected)


def main(args):
    args.output.mkdir(parents=True)
    controls(args)
    for case in workloads(args):
        measure_workload(args, case, args.output / case.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--coupled-probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--large", type=Path)
    parser.add_argument("--limit", type=float, default=7.)
    parser.add_argument("--large-limit", type=float, default=90.)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
