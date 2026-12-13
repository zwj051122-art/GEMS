"""Crossed-geometry B3 experiment with independent topology and LP validation."""

import argparse
import csv
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cupy as cp
import numpy as np
from scipy import sparse

from b3_censor import MODES, report

for package in ("gems_s1", "gems_stage2", "gems_b2", "gems_iii"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / package))
from attribution import benchmark
from b3 import TOPOLOGIES, coupling
from b3_decision import features, identify, observed_decomposition
from block_structure import matrices
from coordination import coordinates
from lp import known_optimum, quality, read_mps, write_mps
from run_s1 import call


GEOMETRIES = ((16, 64), (16, 128), (32, 64), (32, 128))
NEW_GEOMETRIES = ((24, 128), (32, 96))
OPERATOR_METHODS = ("C1_csr", "C1_flat_csr", "C2_matched", "C5_direct", "C6_fused")


def configs(smoke, key_only):
    if smoke:
        geometries = ((16, 64),)
        topologies = ("concentrated", "chain")
    elif key_only:
        geometries = ((16, 64), (32, 128))
        topologies = TOPOLOGIES
    else:
        geometries = GEOMETRIES
        topologies = TOPOLOGIES
    rates = (.08,) if smoke or key_only else (.08, .20)
    for (blocks, width), rate, topology in product(geometries, rates, topologies):
        yield "train", "observed_geometry", 241, blocks, width, rate, topology
    for (blocks, width), topology in product(geometries, topologies):
        yield "holdout", "new_seed_and_ratio", 997, blocks, width, .12, topology
    if not smoke and not key_only:
        for (blocks, width), topology in product(NEW_GEOMETRIES, TOPOLOGIES):
            yield "holdout", "new_geometry_seed_and_ratio", 1621, blocks, width, .12, topology


def open_writer(handle, fields):
    writer = csv.DictWriter(handle, fields)
    writer.writeheader()
    return writer


def solve_case(args, directory, model, lp, reference, local_rows, order):
    for layout in order:
        for key in ("GEMS_R2_SCAN", "GEMS_R2_CHECK", "GEMS_B2_COORD", "GEMS_B2_LOCAL_ROWS"):
            os.environ.pop(key, None)
        if layout != "csr":
            os.environ.update(GEMS_B2_COORD=layout, GEMS_B2_LOCAL_ROWS=str(local_rows))
        log = directory / layout
        setup, samples, steps, wall = call(args.probe, model, "isolated", "D", 0, 1, args.limit, log)
        sample = samples[0]
        route = f"GEMS_B2_COORD,{layout},{local_rows}" if layout != "csr" else "GEMS_R2,csr,0"
        if route not in log.with_suffix(".stderr").read_text().splitlines():
            raise ValueError(f"Backend telemetry missing for {log}")
        started = perf_counter()
        metrics = quality(lp, sample, reference)
        verify_ms = (perf_counter() - started) * 1000
        step = steps[0]
        yield dict(
            mode=layout, session="cold", api_wall_ms=sample["api_wall_ms"], end_to_end_ms=wall + verify_ms,
            verify_ms=verify_ms, init_ms=setup["init_ms"], parse_ms=setup["parse_ms"],
            iterations=sample["iterations"], status=sample["termination"],
            active_step_path=step[1] if step else None, initial_power_iterations=int(step[2]) if step else None,
            reference_objective=reference, **metrics,
        )


def record_case(args, config, number, writers):
    split, subgroup, seed, blocks, width, target, topology = config
    local, _ = matrices(blocks, width, 0, seed)
    total = round(local.nnz * target / (1 - target))
    coupled = coupling(topology, blocks, width, total, seed)
    original = sparse.vstack((local, coupled), format="csr")
    case = f"{split}-seed{seed}-k{blocks}-w{width}-rho{target:g}-{topology}"
    directory = args.output / case
    directory.mkdir()
    lp, x, y = known_optimum(original, seed + 917)
    reference = float(lp.cost @ x)
    model = (directory / "original.mps").resolve()
    write_mps(lp, model)
    np.savez_compressed(directory / "known_optimal.npz", x=x, y=y, objective=reference)
    archived = read_mps(model)
    crossing, ids = observed_decomposition(archived.a, blocks)
    expected = (local.shape[0] + np.flatnonzero(np.diff(coupled.indptr))).tolist()
    if ids != expected or crossing.nnz != coupled.nnz:
        raise RuntimeError(f"Crossing rows or structural NNZ differ for {case}")
    detail = features(crossing, blocks, width)
    detected = identify(detail, blocks)
    meta = dict(case=case, split=split, subgroup=subgroup, seed=seed, topology=topology, detected=detected,
                blocks=blocks, block_vars=width, rho_target=target, rho=coupled.nnz / original.nnz,
                rows=original.shape[0], cols=original.shape[1], nnz=original.nnz, coupling_nnz=coupled.nnz,
                local_rows=local.shape[0])
    writers["structures"].writerow(dict(**meta, **detail, crossing_rows_verified=True,
                                       topology_matches=detected == topology))
    for direction, dimension in (("Ax", original.shape[1]), ("ATx", original.shape[0])):
        vector = np.random.default_rng(seed + 74).uniform(-1, 1, dimension)
        matrix, ops = coordinates(local, coupled, vector, direction, blocks=blocks)
        benchmark(writers["operators"], dict(**meta, direction=direction),
                  [(name, *ops[name]) for name in OPERATOR_METHODS], matrix @ vector, args)
    rotate = number % len(MODES)
    order = MODES[rotate:] + MODES[:rotate]
    accepted, timed_out = 0, 0
    for entry in solve_case(args, directory, model, lp, reference, local.shape[0], order):
        writers["solves"].writerow(dict(**meta, **entry))
        accepted += entry["passes"]
        timed_out += entry["status"] == 5
    print(f"{case}: {accepted}/4 verified, {timed_out}/4 time limits", flush=True)


def run(args):
    if args.limit <= 0 or args.warmups < 0 or args.repeats <= 0:
        raise ValueError("Use a positive limit and repeat count and nonnegative warmups")
    args.output.mkdir(parents=True)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = device["name"]
    (args.output / "environment.json").write_text(json.dumps(dict(
        gpu=name.decode() if isinstance(name, bytes) else name, compute_capability=[device["major"], device["minor"]],
        memory_bytes=device["totalGlobalMem"], driver=cp.cuda.runtime.driverGetVersion(),
        runtime=cp.cuda.runtime.runtimeGetVersion(), cap_seconds=args.limit,
        operator_warmups=args.warmups, operator_repeats=args.repeats, smoke=args.smoke,
        key_only=args.key_only,
    ), indent=2) + "\n")
    common = ("case split subgroup seed topology detected blocks block_vars rho_target rho rows cols "
              "nnz coupling_nnz local_rows").split()
    with (args.output / "structures.csv").open("w", newline="") as s, (
            args.output / "operators.csv").open("w", newline="") as o, (
            args.output / "solves.csv").open("w", newline="") as l:
        writers = dict(
            structures=open_writer(s, common + ("active_coupling_rows active_coupling_cols effective_coupling_rows "
                "max_coupling_row_nnz p95_coupling_row_nnz max_coupling_col_nnz avg_blocks_per_row "
                "max_blocks_per_row avg_span_fraction max_span_fraction median_column_gap "
                "crossing_rows_verified topology_matches").split()),
            operators=open_writer(o, common + ("direction method dispatch repeat cuda_us wall_us "
                "logical_matrix_bytes max_abs_error").split()),
            solves=open_writer(l, common + ("mode session api_wall_ms end_to_end_ms verify_ms init_ms parse_ms "
                "iterations status active_step_path initial_power_iterations reference_objective objective "
                "primal_residual dual_residual relative_gap relative_objective_error passes").split()),
        )
        for number, config in enumerate(configs(args.smoke, args.key_only)):
            record_case(args, config, number, writers)
            for handle in (s, o, l):
                handle.flush()
    print(json.dumps(report(args.output, args.limit * 1000), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=.6)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--smoke", action="store_true")
    scope.add_argument("--key-only", action="store_true", help="Matched 20-case cross-device subset")
    run(parser.parse_args())
