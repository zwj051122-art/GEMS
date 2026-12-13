"""Measure exact recognition and original-LP checks under controlled mutations."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse

from rules import analyze, compare_orders, materialize, take
from runtime import highs_solve
from lp import LP, quality
import r3


def mutations(t, seed):
    rng = np.random.default_rng(seed)
    stock = r3.stock(t, seed)
    for form in ("explicit", "recurrence"):
        lp = r3.materialize(stock, form)
        m, n = lp.a.shape
        rows, cols = np.arange(m), np.arange(n)
        row_perm, col_perm = rng.permutation(rows), rng.permutation(cols)
        for label, r, c in (("identity", rows, cols), ("row_permutation", row_perm, cols),
                             ("column_permutation", rows, col_perm), ("both_permutations", row_perm, col_perm)):
            yield form, label, True, take(lp, r, c)
        if form == "explicit":
            # Keep the negative controls feasible while changing only the structural guard under test.
            for label, replacement in (("coefficient_plus_1e-8", 1.+1e-8),
                                       ("coefficient_plus_1e-3", 1.+1e-3),
                                       ("one_sign_flip", -1.), ("one_missing_entry", 0.)):
                a = lp.a.copy()
                a.data[a.indptr[-2]] = replacement
                a.eliminate_zeros()
                middle = a @ ((lp.lo + lp.hi)/2)
                yield form, label, False, replace(lp, a=a, row_lo=middle-1, row_hi=middle+1)
            yield form, "one_missing_nonterminal_row", False, take(lp, np.delete(rows, t//2), cols)
        else:
            # Delete an interior predecessor entry while preserving feasibility.
            # A planted feasible center determines a harmless modified equality RHS.
            a = lp.a.copy()
            row = t//2
            start, stop = a.indptr[row:row+2]
            predecessor = start + np.flatnonzero(a.indices[start:stop] == t+row-1)[0]
            a.data[predecessor] = 0.
            a.eliminate_zeros()
            x = np.minimum((lp.lo[:t] + lp.hi[:t])/2, lp.hi[:t])
            z = np.cumsum(x)
            center = np.r_[x, z]
            rhs = a @ center
            yield form, "broken_path", False, replace(lp, a=a, row_lo=rhs, row_hi=rhs,
                                                      lo=np.minimum(lp.lo, center), hi=np.maximum(lp.hi, center))
            cost = lp.cost.copy()
            cost[t] = .125
            yield form, "inventory_cost_present", False, replace(lp, cost=cost)


def block_case(sizes, seed):
    models = [r3.materialize(r3.stock(t, seed+j), "explicit") for j, t in enumerate(sizes)]
    a = sparse.block_diag([lp.a for lp in models], format="csr")
    fields = [np.concatenate([getattr(lp, key) for lp in models])
              for key in ("cost", "lo", "hi", "row_lo", "row_hi")]
    rng = np.random.default_rng(seed)
    return take(LP(a, *fields, offset=5.25), rng.permutation(a.shape[0]), rng.permutation(a.shape[1]))


def validation(lp, analysis, expected):
    name = "recurrence_csr_power_iteration" if expected else "original_csr_power_iteration"
    candidate = next(c for c in analysis.candidates if c.name == name)
    prepared = materialize(lp, analysis, candidate)
    original = highs_solve(lp, 15.)
    if not original["optimal"]:
        raise ValueError(f"Original HiGHS solve failed: {original['termination']}")
    ref = float(lp.cost @ np.asarray(original["primal"]) + lp.offset)
    solution = prepared.recover(highs_solve(prepared.lp, 15.)) if expected else original
    check = quality(lp, solution, ref)
    if not check["passes"]:
        raise ValueError(f"Original space verification failed: {check}")
    return dict(candidate=name, transformed_nnz=prepared.lp.a.nnz, **check)


def conflict_checks():
    lp = block_case((32, 32), 255)
    analysis = analyze(lp, blocks=2)
    recurrence = next(c for c in analysis.candidates if c.name == "recurrence_csr_power_iteration")
    lifted = materialize(lp, analysis, recurrence)
    refreshed = analyze(lifted.lp, blocks=2)
    yield dict(test="stale_coupling_map", passed=bool(analysis.crossing_rows and not refreshed.crossing_rows),
               detail=f"original crossing rows {len(analysis.crossing_rows)}; refreshed {len(refreshed.crossing_rows)}")
    yield dict(test="scan_requires_one_explicit_prefix", passed=not any(c.backend == "scan"
               for c in (*analysis.candidates, *refreshed.candidates)), detail="Scan excluded for multi-prefix and recurrence")

    coupled = replace(lp, a=sparse.vstack((sparse.csr_matrix(np.ones((1, lp.a.shape[1]))), lp.a), format="csr"),
                      row_lo=np.r_[0, lp.row_lo], row_hi=np.r_[lp.hi.sum(), lp.row_hi])
    coupled_analysis = analyze(coupled, blocks=2)
    order_check = compare_orders(coupled)
    row_candidate = next(c for c in coupled_analysis.candidates if c.backend == "fused")
    prepared = materialize(coupled, coupled_analysis, row_candidate)
    recovered = prepared.recover(highs_solve(prepared.lp, 15.))
    yield dict(test="cross_block_constraint_invalidates_independent_lift",
               passed=bool(not order_check["compatible"] and quality(coupled, recovered, None)["passes"]),
               detail="Independent recurrence blocked; verified separate B3 row permutation and dual map")

    registered = {c.name for c in analyze(lp, enabled_rules=()).candidates}
    baseline = {"original_csr_power_iteration", "original_cpu_highs"}
    yield dict(test="disabled_rules_keep_original_routes", passed=registered == baseline,
               detail="Only verified identity routes generated")


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    results, composition = [], []
    for t in (32, 96, 192):
        for seed in (109, 887):
            for form, mutation, expected, lp in mutations(t, seed):
                start = perf_counter()
                analysis = analyze(lp)
                analysis_ms = (perf_counter()-start)*1000
                observed = analysis.cumulative is not None
                if observed != expected:
                    raise ValueError(f"{t} {seed} {form} {mutation}: expected {expected}, got {observed}")
                results.append(dict(periods=t, seed=seed, form=form, mutation=mutation, expected=expected,
                                    recognized=observed, analysis_ms=analysis_ms,
                                    **validation(lp, analysis, expected)))
    for sizes in ((32, 64), (17, 49, 96), (96, 192, 256)):
        for seed in (71, 801):
            lp = block_case(sizes, seed)
            valid = validation(lp, analyze(lp), True)
            for repeat in range(5):
                measured = compare_orders(lp)
                if not measured["compatible"] or measured["found_components"] != len(sizes):
                    raise ValueError(f"Composition order conflict under exact independent blocks: {sizes}")
                composition.append(dict(periods="/".join(map(str, sizes)), seed=seed, repeat=repeat,
                                        **measured, **valid))
    write(output / "r3_robustness.csv", results)
    write(output / "rule_orders.csv", composition)
    conflicts = list(conflict_checks())
    if not all(record["passed"] for record in conflicts):
        raise ValueError(f"Incompatible rule composition was allowed: {conflicts}")
    write(output / "rule_conflicts.csv", conflicts)
    print(f"{sum(r['recognized'] for r in results)}/{len(results)} recognized, all expected")
    print(f"{len(composition)} order comparisons passed exact equivalence and original-LP validation")
    print(f"{len(conflicts)} conflict checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
