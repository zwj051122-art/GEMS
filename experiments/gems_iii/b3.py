"""Coupling topology sweeps at fixed dimensions and nonzero budgets."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from b3_decision import features, identify, METHODS
from lp import known_optimum, write_mps

for package in ("gems_b2", "gems_stage2"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / package))
from attribution import benchmark
from block_structure import matrices
from coordination import coordinates
from coupled_solves import sample


TOPOLOGIES = ("concentrated", "dispersed", "chain", "global", "irregular")
RATES = (.01, .05, .1, .2)
NC = 128


def counts_for(total, active, skew):
    if total < active * 2:
        raise ValueError("Each active coupling row needs entries in at least two blocks")
    order = np.arange(1, active + 1)
    weights = order ** (-.65) if skew else np.ones(active)
    apportioned = (total - 2 * active) * weights / weights.sum()
    add = np.floor(apportioned).astype(np.int32)
    add[np.argsort(-(apportioned - add), kind="stable")[:total - 2 * active - add.sum()]] += 1
    return np.r_[add + 2, np.zeros(NC - active, dtype=np.int32)]


def coupling(topology, blocks, block_vars, total, seed):
    rng = np.random.default_rng(seed + 17)
    active = {"concentrated": 8, "global": 64}.get(topology, NC)
    lengths = counts_for(total, active, topology == "irregular")
    if topology == "irregular":
        rng.shuffle(lengths)
    index = np.empty(total, dtype=np.int32)
    ptr = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    for r, degree in enumerate(lengths):
        if not degree:
            continue
        if topology == "chain":
            i = r % (blocks - 1)
            allowed = np.array([i, i+1])
        elif topology == "dispersed":
            i = rng.integers(blocks)
            j = (i + rng.integers(blocks // 3, 2 * blocks // 3 + 1)) % blocks
            allowed = np.array([i, j])
        elif topology == "irregular":
            span = min(blocks, max(2, int(rng.integers(2, blocks + 1))))
            allowed = rng.choice(blocks, size=span, replace=False)
        else:
            allowed = rng.permutation(blocks)
        groups = allowed[:min(len(allowed), degree)]
        first = groups * block_vars + rng.integers(block_vars, size=len(groups))
        universe = (allowed[:, None] * block_vars + np.arange(block_vars)).ravel()
        extra = rng.choice(np.setdiff1d(universe, first), size=degree - len(first), replace=False)
        index[ptr[r]:ptr[r+1]] = np.sort(np.r_[first, extra])
    # Rate and seed determine the coefficient multiset, independently of the topology.
    weights = np.random.default_rng(seed + 23).uniform(.25, 1.25, total)
    return sparse.csr_matrix((weights, index, ptr), shape=(NC, blocks * block_vars))


def configs():
    for blocks, rate, topology in itertools.product((64,), RATES, TOPOLOGIES):
        yield "train", 119, blocks, rate, topology, True
    for topology in TOPOLOGIES:
        yield "holdout", 713, 64, .075, topology, True
    for blocks, topology in itertools.product((16, 128), ("concentrated", "chain")):
        yield "block_size", 119, blocks, .05, topology, False


def record_case(args, setting, writers):
    split, seed, blocks, target, topology, do_full = setting
    block_vars = 8192 // blocks
    local, _ = matrices(blocks, block_vars, 0, seed)
    total = round(local.nnz * target / (1-target))
    coupled = coupling(topology, blocks, block_vars, total, seed)
    a = sparse.vstack((local, coupled), format="csr")
    rho = coupled.nnz / a.nnz
    fixture = f"{split}-k{blocks}-rho{target:g}-{topology}"
    directory = args.output / fixture
    directory.mkdir()
    info = features(coupled, blocks, block_vars)
    label = identify(info, blocks)
    meta = dict(case=fixture, split=split, seed=seed, topology=topology, detected=label, blocks=blocks,
                block_vars=block_vars, rho_target=target, rho=rho, rows=a.shape[0], cols=a.shape[1],
                nnz=a.nnz, coupling_nnz=coupled.nnz)
    features_record = dict(**meta, **info)
    (directory / "structure.json").write_text(json.dumps(features_record, indent=2))
    sparse.save_npz(directory / "coupling.npz", coupled)
    writers["structures"].writerow(features_record)
    for direction, n in (("Ax", a.shape[1]), ("ATx", a.shape[0])):
        x = np.random.default_rng(seed + 74).uniform(-1, 1, n)
        matrix, ops = coordinates(local, coupled, x, direction, blocks=blocks)
        names = ("C1_csr", "C1_flat_csr", "C2_matched", "C5_direct", "C6_fused")
        benchmark(writers["operators"], dict(**meta, direction=direction),
                  [(name, *ops[name]) for name in names], matrix @ x, args)
        np.savez_compressed(directory / f"{direction}.npz", vector=x, product=matrix @ x)

    if not do_full:
        print(f"{fixture}: operators validated", flush=True)
        return
    lp, x, y = known_optimum(a, seed + 917)
    cert = dict(primal=x, row_dual=y, rhs=lp.row_lo, cost=lp.cost)
    model = (directory / "original.mps").resolve()
    write_mps(lp, model)
    np.savez_compressed(directory / "known_optimal.npz", **cert)
    result = []
    for method in METHODS:
        result.extend(sample(args, a, cert, model, directory, method, "cold", 0))
    for method in reversed(METHODS):
        result.extend(sample(args, a, cert, model, directory, method, "warm", 0))
    writers["solves"].writerows(dict(**meta, **row) for row in result)
    print(f"{fixture}: {sum(x['passes'] for x in result)}/{len(result)} accepted", flush=True)


def run(args):
    args.output.mkdir(parents=True)
    fields = ("case split seed topology detected blocks block_vars rho_target rho rows cols nnz coupling_nnz").split()
    inputs = {
        "structures": fields + ("active_coupling_rows active_coupling_cols effective_coupling_rows "
                                 "max_coupling_row_nnz p95_coupling_row_nnz max_coupling_col_nnz "
                                 "avg_blocks_per_row max_blocks_per_row avg_span_fraction max_span_fraction "
                                 "median_column_gap").split(),
        "operators": fields + ("direction method dispatch repeat cuda_us wall_us logical_matrix_bytes "
                                "max_abs_error").split(),
        "solves": fields + ("mode session repeat objective reference_objective end_to_end_ms api_wall_ms "
                             "iterations primal_violation relative_objective_error relative_certificate_gap "
                             "abs_dual_stationarity initial_power_iterations status passes").split(),
    }
    with (args.output / "structures.csv").open("w", newline="") as s, (
            args.output / "operators.csv").open("w", newline="") as o, (
            args.output / "solves.csv").open("w", newline="") as l:
        streams = dict(structures=s, operators=o, solves=l)
        writers = {name: csv.DictWriter(stream, inputs[name]) for name, stream in streams.items()}
        for writer in writers.values():
            writer.writeheader()
        available = [c for c in configs() if not args.cohort or c[0] == args.cohort]
        for setting in available:
            record_case(args, setting, writers)
            for stream in streams.values():
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=("train", "holdout", "block_size"))
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    run(parser.parse_args())
