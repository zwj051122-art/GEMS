"""Compare whole LP solves for inter-block coordination layouts."""

import argparse
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse

for package in ("gems_stage2", "gems_s1"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / package))
from block_structure import matrices
from run_s1 import call


METHODS = ["csr", "split", "direct", "fused"]


def sample(args, a, cert, model, case, mode, session, repeat):
    os.environ.pop("GEMS_R2_SCAN", None)
    os.environ.pop("GEMS_R2_CHECK", None)
    if mode == "csr":
        os.environ.pop("GEMS_B2_COORD", None)
    else:
        os.environ["GEMS_B2_COORD"] = mode
        os.environ["GEMS_B2_LOCAL_ROWS"] = "4096"
    ref = float(cert["cost"] @ cert["primal"])
    warmups, count = (0, 1) if session == "cold" else (1, args.warm)
    log = case / f"{mode}-{session}-{repeat}"
    setup, results, steps, wall = call(args.probe, model, "isolated", "D", warmups, count, 25, log)
    lines = log.with_suffix(".stderr").read_text().splitlines()
    evidence = f"GEMS_B2_COORD,{mode},4096" if mode != "csr" else "GEMS_R2,csr,0"
    if lines.count(evidence) != warmups + count:
        raise ValueError(f"Missing mode telemetry: {log}")
    for i, (row, step) in enumerate(zip(results, steps)):
        started = perf_counter()
        x, y = np.asarray(row["primal"]), np.asarray(row["dual"])
        c, b = cert["cost"], cert["rhs"]
        objective = c @ x
        dual_bound = b @ y + np.minimum(c - a.T @ y, 0).sum()
        relative_gap = abs(objective - dual_bound) / max(1, abs(ref))
        obj_error = abs(objective - ref) / max(1, abs(ref))
        residual = max(0, np.max(np.abs(a @ x - b)), np.max(-x), np.max(x - 1))
        stationarity = np.max(np.abs(c - a.T @ y - np.asarray(row["reduced_cost"])))
        elapsed = 1e3 * (perf_counter() - started)
        yield dict(
            mode=mode, session=session, repeat=repeat+i, objective=objective, reference_objective=ref,
            end_to_end_ms=(wall if session == "cold" else row["api_wall_ms"]) + elapsed,
            api_wall_ms=row["api_wall_ms"], iterations=row["iterations"],
            primal_violation=residual, relative_objective_error=obj_error, relative_certificate_gap=relative_gap,
            abs_dual_stationarity=stationarity, initial_power_iterations=int(step[2]), status=row["termination"],
            passes=row["optimal"] and residual <= 1e-4 and obj_error <= 1e-6 and relative_gap <= 1e-6,
        )


def run(args):
    args.output.mkdir(parents=True)
    with (args.output / "solves.csv").open("w", newline="") as stream:
        writer = None
        for ratio in (0.01, 0.05, 0.1, 0.2):
            source = args.stage2 / f"b1-lp-64-128-{ratio:g}"
            case = args.output / f"rho-{ratio:g}"
            case.mkdir()
            local, coupled = matrices(64, 128, ratio, 119)
            a = sparse.vstack((local, coupled), format="csr")
            a.sort_indices()
            with np.load(source / "certificate.npz") as archived:
                cert = {key: archived[key] for key in archived.files}
            np.testing.assert_allclose(a @ cert["primal"], cert["rhs"], atol=1e-12, rtol=1e-13)
            model = (source / "global.mps").resolve(strict=True)
            all_runs = []
            for repeats in range(args.cold):
                order = METHODS[repeats:] + METHODS[:repeats]
                for mode in order:
                    all_runs.extend(sample(args, a, cert, model, case, mode, "cold", repeats))
            for mode in METHODS[::-1]:
                all_runs.extend(sample(args, a, cert, model, case, mode, "warm", 0))
            for row in all_runs:
                record = dict(rho=coupled.nnz / a.nnz, nnz=a.nnz, **row)
                if writer is None:
                    writer = csv.DictWriter(stream, list(record))
                    writer.writeheader()
                writer.writerow(record)
            stream.flush()
            print(f"rho={ratio:g}: {sum(r['passes'] for r in all_runs)}/{len(all_runs)} accepted",
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cold", type=int, default=2)
    parser.add_argument("--warm", type=int, default=3)
    run(parser.parse_args())
