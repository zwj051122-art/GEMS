"""Independent HiGHS audit of IV-B formulations and structural controls."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import highspy
import numpy as np
from scipy import sparse

from benchmarks import algebraic_candidates, network_case, network_structure, scenario_case, scenario_structure, suite_cases
from lp import LP, quality, read_mps, write_mps
from r3 import materialize, recognize, recover


def highs(lp, path):
    write_mps(lp, path)
    roundtrip = read_mps(path)
    np.testing.assert_allclose(roundtrip.cost, lp.cost, atol=1e-12, rtol=1e-12)
    assert roundtrip.a.shape == lp.a.shape and (roundtrip.a != lp.a).nnz == 0
    solver = highspy.Highs()
    for option, value in (("output_flag", False), ("threads", 1), ("presolve", "off"),
                          ("primal_feasibility_tolerance", 1e-8), ("dual_feasibility_tolerance", 1e-8)):
        assert solver.setOptionValue(option, value) == highspy.HighsStatus.kOk
    assert solver.readModel(str(path)) == highspy.HighsStatus.kOk
    assert solver.run() == highspy.HighsStatus.kOk
    solution = solver.getSolution()
    return dict(status=solver.modelStatusToString(solver.getModelStatus()),
                optimal=solver.getModelStatus() == highspy.HighsModelStatus.kOptimal,
                primal=np.asarray(solution.col_value), dual=np.asarray(solution.row_dual),
                reduced_cost=np.asarray(solution.col_dual))


def permute(lp, seed):
    rng = np.random.default_rng(seed)
    rows, cols = rng.permutation(lp.a.shape[0]), rng.permutation(lp.a.shape[1])
    return LP(lp.a[rows][:, cols].tocsr(), lp.cost[cols], lp.lo[cols], lp.hi[cols],
              lp.row_lo[rows], lp.row_hi[rows], lp.offset)


def audit_case(case, scratch, variant):
    lp = case.lp if variant == "canonical" else permute(case.lp, case.seed + 41)
    original = highs(lp, scratch / "original.mps")
    if not original["optimal"]:
        raise ValueError(f"Missing independent optimum for {case.name}")
    reference = float(lp.cost @ original["primal"] + lp.offset)
    if case.known_objective is not None:
        np.testing.assert_allclose(reference, case.known_objective, rtol=1e-10, atol=1e-10)
    check = quality(lp, original, reference)
    if not check["passes"]:
        raise ValueError(f"Rejected original optimum for {case.name}: {check}")
    if case.family == "inventory":
        model = recognize(lp)
        assert model is not None
        reform = "prefix_to_recurrence"
        transformed = materialize(model, "recurrence")
        trial = recover(highs(transformed, scratch / "candidate.mps"), model.original_form,
                        "recurrence", model.periods)
    else:
        expected = ("network_remove_redundant_conservation" if case.family == "network"
                    else "scenario_merge_nonanticipative_copies")
        proposals = {candidate.name: candidate for candidate in algebraic_candidates(lp)}
        selected = proposals[expected]
        reform, transformed = selected.name, selected.lp
        trial = selected.recover(highs(transformed, scratch / "candidate.mps"))
    check = quality(lp, trial, reference)
    if not check["passes"]:
        raise ValueError(f"Rejected mapped optimum for {case.name} {variant}: {check}")
    return dict(case=case.name, family=case.family, seed=case.seed, holdout=case.metadata["holdout"],
                variant=variant, candidate=reform, original_rows=lp.a.shape[0], original_cols=lp.a.shape[1],
                original_nnz=lp.a.nnz, transformed_rows=transformed.a.shape[0], transformed_cols=transformed.a.shape[1],
                transformed_nnz=transformed.a.nnz, reference=reference, **check)


def controls(scratch):
    net = network_case(16, 3, 451).lp
    network = network_structure(net)
    rhs = net.row_lo.copy()
    rhs[network.dropped[0]] += .125
    upper = net.row_hi.copy()
    upper[network.dropped[0]] += .125
    unbalanced = replace(net, row_lo=rhs, row_hi=upper)
    incomplete = net.a.tolil()
    incomplete[network.capacity_rows[0], 0] = 0.

    scenario = scenario_case(16, 3, 821).lp
    structure = scenario_structure(scenario)
    tie = structure.tied_rows[0]
    perturbed = scenario.a.tolil()
    perturbed.data[tie][0] *= 1.01
    keep = np.arange(scenario.a.shape[0]) != tie
    partial = replace(scenario, a=scenario.a[keep], row_lo=scenario.row_lo[keep], row_hi=scenario.row_hi[keep])
    members = np.flatnonzero(structure.column_group == structure.column_group[0])
    cycle = sparse.csr_matrix(([-1., 1.], ([0, 0], members[1:])), shape=(1, scenario.a.shape[1]))
    cyclic = replace(scenario, a=sparse.vstack((scenario.a, cycle), format="csr"),
                     row_lo=np.r_[scenario.row_lo, 0.], row_hi=np.r_[scenario.row_hi, 0.])
    lo, hi = scenario.lo.copy(), scenario.hi.copy()
    lo[members[0]], hi[members[1]] = 1.5, .5
    original = highs(scenario, scratch / "original.mps")
    assert original["optimal"]
    reference = float(scenario.cost @ original["primal"])
    value = np.clip(original["primal"][members[0]], 0., 2.)
    lo_ok, hi_ok = scenario.lo.copy(), scenario.hi.copy()
    lo_ok[members[0]] = hi_ok[members[1]] = value
    differing_bounds = replace(scenario, lo=lo_ok, hi=hi_ok)
    recognized = algebraic_candidates(differing_bounds)[0]
    recovered = recognized.recover(highs(recognized.lp, scratch / "candidate.mps"))
    outcomes = {
        "unbalanced_network_rhs_recognized_but_not_reduced": (
            network_structure(unbalanced) is not None and not algebraic_candidates(unbalanced)),
        "unbalanced_network_rhs_independently_infeasible": highs(unbalanced, scratch / "negative.mps")["status"] == "Infeasible",
        "incomplete_network_capacity_rejected": network_structure(replace(net, a=incomplete.tocsr())) is None,
        "perturbed_nonanticipativity_rejected": scenario_structure(replace(scenario, a=perturbed.tocsr())) is None,
        "incomplete_nonanticipativity_rejected": scenario_structure(partial) is None,
        "cyclic_nonanticipativity_rejected": scenario_structure(cyclic) is None,
        "empty_shared_bound_intersection_rejected": not algebraic_candidates(replace(scenario, lo=lo, hi=hi)),
        "nonidentical_copy_bounds_preserve_original_kkt": quality(differing_bounds, recovered, reference)["passes"],
    }
    if not all(outcomes.values()):
        raise ValueError(outcomes)
    return [dict(control=name, passes=passed) for name, passed in outcomes.items()]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        audited = []
        for case in suite_cases():
            audited.append(audit_case(case, scratch, "canonical"))
            if case.family in ("network", "scenario"):
                audited.append(audit_case(case, scratch, "row_and_column_permuted"))
        status = controls(scratch)
    write_csv(output / "ivb_cpu_audit.csv", audited)
    write_csv(output / "ivb_controls.csv", status)
    print(f"IV-B independent HiGHS verification: {len(audited)} LP comparisons and {len(status)} controls passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
