"""GEMS-SC1 certificate audit and generalization suite for bounded LPs."""

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np

from lp import known_optimum, quality, read_mps, write_mps, write_tiny_equality_fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_s1"))
from check_spectrum import leading_singular_values, read_csr
from run_s1 import call, solve_highs


@dataclass
class Case:
    name: str
    group: str
    source: Path | None = None
    values: np.ndarray | None = None
    profile: str = "isolated"
    env: dict | None = None
    tiny: bool = False
    expect: str | None = None


def balanced(a):
    """Extract row/column switching signs, or return None on a conflict."""
    edges = a.tocoo()
    if not np.isfinite(edges.data).all() or not np.any(edges.data):
        return None
    m, n = a.shape
    graph = [[] for _ in range(m + n)]
    for i, j, value in zip(edges.row.tolist(), edges.col.tolist(), edges.data.tolist()):
        if value:
            sign = 1 if value > 0 else -1
            graph[i].append((m+j, sign))
            graph[m+j].append((i, sign))
    signs = np.zeros(m+n, dtype=np.int8)
    for i, links in enumerate(graph):
        if signs[i] or not links:
            continue
        signs[i] = 1
        queue = [i]
        for j in queue:
            for k, sign in graph[j]:
                candidate = signs[j] * sign
                if signs[k] == -candidate:
                    return None
                if not signs[k]:
                    signs[k] = candidate
                    queue.append(k)
    return np.where(signs == 0, 1, signs)


def certificate(before, actual, pc_enabled, alpha):
    """Audit the realized PC operator and return the applicable certificate.

    The analytical bound applies to the intended scaling. The Frobenius
    difference between that operator and the recorded FP64 operator is an
    upper bound on the perturbation to the numerical spectral norm.
    """
    row_sum = np.asarray(abs(before).sum(axis=1)).ravel()
    col_sum = np.asarray(abs(before).sum(axis=0)).ravel()
    occupied_r = np.diff(before.indptr) > 0
    occupied_c = np.bincount(before.indices, minlength=before.shape[1]) > 0
    sums = np.r_[row_sum[occupied_r], col_sum[occupied_c]]
    valid = bool(pc_enabled and alpha == 1 and len(sums) and
                 np.isfinite(sums).all() and (sums > 0).all())
    clamped_r = int((occupied_r & (row_sum < 1e-12)).sum())
    clamped_c = int((occupied_c & (col_sum < 1e-12)).sum())
    signs = balanced(before)
    normalizer_error = None
    usable = False
    if valid and actual.shape == before.shape:
        d = np.sqrt(np.where(row_sum < 1e-12, 1., row_sum))
        e = np.sqrt(np.where(col_sum < 1e-12, 1., col_sum))
        expected = before.multiply(1 / d[:, None]).multiply(1 / e).tocsr()
        delta = expected - actual
        normalizer_error = float(np.linalg.norm(delta.data))
        # The cuPDLPx step also allows its 0.2% safety margin for FP64 roundoff.
        usable = bool(np.isfinite(normalizer_error) and normalizer_error <= 1e-12 and
                      (1 + normalizer_error) * 0.998 < 1)
    exact = usable and signs is not None and clamped_r == 0 and clamped_c == 0
    return dict(certificate="pc_exact_one" if exact else "pc_upper_bound" if usable else "fallback",
                upper_bound=1. + normalizer_error if usable else None,
                balanced=signs is not None, empty_rows=int((~occupied_r).sum()),
                empty_cols=int((~occupied_c).sum()), clamped_rows=clamped_r,
                clamped_cols=clamped_c, fro_scaling_error=normalizer_error)


def cases(stage2, s1):
    rng = np.random.default_rng(811)
    positive = rng.uniform(.2, 1.5, (72, 128)) * (rng.random((72, 128)) < .12)
    positive[:2, :2] = [[1., .5], [.75, 1.25]]
    signed = positive * rng.choice((-1., 1.), (72, 1)) * rng.choice((-1., 1.), (1, 128))
    weighted = np.geomspace(0.01, 100., 72)[:, None] * signed * np.geomspace(.1, 10., 128)
    frustrated = signed.copy()
    frustrated[0, 0] *= -1
    vacant = np.pad(signed, ((0, 2), (0, 3)))
    tiny = np.pad(np.array([[1., .5], [.5, 1.]]), ((0, 2), (0, 3)))
    tiny[2, [0, 2]] = [1.0e-14, 4.0e-14]
    tiny[3, 4] = 3.0e-14
    hadamard = np.array([[1., 1.], [1., -1.]])
    no_eq = {"GEMS_SC1_GEO": "0", "GEMS_SC1_RUIZ": "0"}
    inventory = s1 / "main/t512-recurrence.mps"
    gap = stage2 / "gap-aligned/gapa-3-10x100/original.mps"
    yield Case("inventory", "S-A", source=inventory, expect="pc_exact_one")
    yield Case("inventory_presolve", "S-A", source=inventory, profile="default", expect="pc_exact_one")
    yield Case("balanced_signed", "S-B", values=signed, expect="pc_exact_one")
    yield Case("weighted_balanced", "S-B", values=weighted, expect="pc_exact_one")
    yield Case("weighted_ruiz3", "S-B", values=weighted,
               env={"GEMS_SC1_GEO": "0", "GEMS_SC1_RUIZ": "3"}, expect="pc_exact_one")
    yield Case("balanced_vacant", "S-B", values=vacant, expect="pc_exact_one")
    yield Case("gap", "S-B", source=gap, expect="pc_exact_one")
    yield Case("gap_presolve", "S-B", source=gap, profile="default", expect="pc_exact_one")
    yield Case("negative_cycle", "S-C", values=hadamard, expect="pc_upper_bound")
    yield Case("negative_cycle_sparse", "S-C", values=frustrated, expect="pc_upper_bound")
    yield Case("clamp", "S-D", values=tiny, env=dict(no_eq, GEMS_SC1_ZERO_TOL="1e-17"),
               tiny=True, expect="pc_upper_bound")
    yield Case("pc_disabled", "S-D", values=hadamard, env=no_eq,
               profile="no_pc", expect="fallback")
    yield Case("pc_alpha_half", "S-D", values=weighted,
               env=dict(no_eq, GEMS_SC1_ALPHA=".5"), expect="fallback")


def fixtures(case, directory):
    path = directory / "original.mps"
    if case.source:
        shutil.copyfile(case.source, path)
        lp = read_mps(path)
        ref = solve_highs(path)
        if ref.status != "Optimal":
            raise RuntimeError(f"No HiGHS reference for {case.name}")
        reference = float(lp.cost @ ref.primal + lp.offset)
    else:
        lp, x, y = known_optimum(case.values, 201)
        writer = write_tiny_equality_fixture if case.tiny else write_mps
        writer(lp, path)
        reference = float(lp.cost @ x)
        np.savez_compressed(directory / "known_optimal.npz", x=x, y=y, objective=reference)
    return path, lp, reference


def set_case_environment(case):
    for name in tuple(os.environ):
        if name.startswith("GEMS_SC1_") or name in ("GEMS_R2_SCAN", "GEMS_R2_CHECK", "GEMS_B2_COORD"):
            os.environ.pop(name)
    os.environ.update(case.env or {})


def run_case(args, case, directory):
    path, lp, ref = fixtures(case, directory)
    set_case_environment(case)
    dump = directory / "matrices"
    dump.mkdir()
    setup, _, _, _ = call(args.probe, path, case.profile, "C", 0, 1, 20,
                           directory / "capture", dump=dump)
    before, actual = (read_csr(dump / f"{name}.csr") for name in ("before_pc", "norm_input"))
    audit = certificate(before, actual, setup["pc"], setup["alpha"])
    assert audit["certificate"] == case.expect, (case.name, audit)
    s1, s2, residual = leading_singular_values(actual)
    if audit["certificate"] != "fallback" and not s1 <= audit["upper_bound"] + 1e-12:
        raise RuntimeError(f"Invalid upper bound for {case.name}")
    if audit["certificate"] == "pc_exact_one" and not np.isclose(s1, 1., rtol=1e-12, atol=1e-12):
        raise RuntimeError(f"Invalid equality certificate for {case.name}")
    if case.tiny and not audit["clamped_rows"] + audit["clamped_cols"]:
        raise RuntimeError("A real matrix clamp was not exercised")
    if case.name == "balanced_vacant" and not audit["empty_rows"] and not audit["empty_cols"]:
        raise RuntimeError("Empty rows/cols were not exercised")
    meta = dict(case=case.name, group=case.group, profile=case.profile, original_rows=lp.a.shape[0],
                original_cols=lp.a.shape[1], original_nnz=lp.a.nnz, actual_rows=actual.shape[0],
                actual_cols=actual.shape[1], actual_nnz=actual.nnz, sigma1=s1, sigma2=s2,
                eigen_residual=residual, **audit, **setup)
    (directory / "certificate.json").write_text(json.dumps({**meta, "environment": case.env}, indent=2))
    samples = []
    expected_paths = {
        "power": "power_", "upper": "pc_bound" if audit["certificate"] != "fallback" else "power_",
        "sign": "pc_sign_certificate" if audit["certificate"] == "pc_exact_one" else "power_",
    }
    for name, mode in (("power", "A"), ("upper", "C"), ("sign", "D")):
        for session, warmups, repeats in (("cold", 0, 1), ("warm", 1, 3)):
            _, solutions, steps, elapsed = call(args.probe, path, case.profile, mode, warmups, repeats,
                                                20, directory / f"{name}-{session}")
            for i, (solution, step) in enumerate(zip(solutions, steps)):
                if not step or not step[1].startswith(expected_paths[name]):
                    raise RuntimeError(f"Unexpected {case.name} {name} route: {step}")
                started = perf_counter()
                check = quality(lp, solution, ref)
                validation_ms = 1000 * (perf_counter() - started)
                samples.append(dict(
                    case=case.name, group=case.group, profile=case.profile, mode=name, session=session,
                    repeat=i, actual_route=step[1], power_iterations=int(step[2]), eta=float(step[4]),
                    step_ms=float(step[5]), clamp_guard=int(step[6]), iterations=solution["iterations"],
                    end_to_end_ms=(elapsed if session == "cold" else solution["api_wall_ms"]) + validation_ms,
                    solver_dual_relative=solution["native_dual"], **check))
    return meta, samples


def run(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    with (args.output / "certificates.csv").open("w", newline="") as cert, (
            args.output / "solves.csv").open("w", newline="") as solve:
        cw = sw = None
        for case in cases(args.stage2, args.s1):
            directory = args.output / case.name
            directory.mkdir()
            meta, results = run_case(args, case, directory)
            if cw is None:
                cw, sw = csv.DictWriter(cert, list(meta)), csv.DictWriter(solve, list(results[0]))
                cw.writeheader()
                sw.writeheader()
            cw.writerow(meta)
            sw.writerows(results)
            cert.flush()
            solve.flush()
            print(f"{case.name}: {meta['certificate']}, {sum(x['passes'] for x in results)}/{len(results)} accepted", flush=True)
            if not all(x["passes"] for x in results):
                raise ValueError(f"Original-model quality check failed for {case.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--s1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
