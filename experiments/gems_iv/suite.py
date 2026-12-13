"""Collect matched IV-B CPU/GPU candidate measurements for IV-C and IV-D."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np

from benchmarks import network_candidate, network_structure, scenario_candidate, scenario_structure, suite_cases
from rules import Candidate, Prepared, analyze, materialize, registry
from runtime import Device, execute, highs_solve
from lp import quality, write_mps


@dataclass(frozen=True)
class Plan:
    candidate: Candidate
    prepare: Callable[[], Prepared]


def plans(lp, blocks, hardware):
    network, scenario = network_structure(lp), scenario_structure(lp)
    if blocks is None:
        groups = network.commodity if network is not None else scenario.column_scenario if scenario is not None else None
        if groups is not None:
            count = len(np.unique(groups))
            if len(groups) % count == 0:
                partition = groups.reshape(count, -1)
                if np.all(partition == partition[:, :1]) and len(set(partition[:, 0])) == count:
                    blocks = count
        blocks = blocks or 1
    analysis = analyze(lp, hardware=hardware["gpu_name"], blocks=blocks)
    candidates = [Plan(c, lambda c=c: materialize(lp, analysis, c)) for c in analysis.candidates if c.compatible]
    for item, rule in ((network_candidate(lp, network), "GEMS-NET1"), (scenario_candidate(lp, scenario), "GEMS-NA1")):
        if item is None:
            continue
        for initializer, label in (("A", "csr_power_iteration"), ("C", "csr_pc_upper_bound")):
            ids = (rule,) if initializer == "A" else (rule, "GEMS-SC1")
            candidate = Candidate(f"{item.name}__{label}", "csr", initializer, ids,
                                  reason="verified algebraic rewrite with original-space recovery")
            def prepare(item=item, rule=rule):
                return Prepared(item.lp, item.recover, dict(verified=True, rule=rule, **item.evidence))
            candidates.append(Plan(candidate, prepare))
    structural = dict(analysis.features)
    structural.update(network_recognized=int(network is not None), scenario_recognized=int(scenario is not None))
    return structural, candidates, analysis.conflicts


def reference_objective(case):
    cpu = highs_solve(case.lp, 30)
    check = quality(case.lp, cpu, case.known_objective)
    if not check["passes"]:
        raise RuntimeError(f"Independent HiGHS reference failed for {case.name}: {check}")
    return check["objective"]


def append_csv(path, rows):
    if not rows:
        return
    existing = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        names = list(dict.fromkeys(key for row in rows for key in row))
        if existing:
            with path.open(newline="", encoding="utf-8") as stream:
                names = next(csv.reader(stream))
        writer = csv.DictWriter(file, names)
        if not existing:
            writer.writeheader()
        writer.writerows(rows)


STRUCTURAL = (
    "rows", "cols", "nnz", "density", "max_row_nnz", "max_col_nnz", "mean_row_nnz", "mean_col_nnz",
    "std_row_nnz", "std_col_nnz", "component_count", "balanced", "blocks", "cumulative_periods",
    "coupling_nnz", "rho", "active_coupling_rows", "active_coupling_cols", "effective_coupling_rows",
    "max_coupling_row_nnz", "p95_coupling_row_nnz", "max_coupling_col_nnz", "avg_blocks_per_row",
    "max_blocks_per_row", "avg_span_fraction", "max_span_fraction", "median_column_gap",
    "network_recognized", "scenario_recognized", "coupling_topology",
)


def feature_record(features):
    return {name: features.get(name, "unavailable" if name == "coupling_topology" else 0)
            for name in STRUCTURAL}


def run(args):
    args.output.mkdir(parents=True)
    device = Device()
    versions = registry()
    trials = Counter()
    examples = list(suite_cases())
    if args.smoke:
        examples = [next(c for c in examples if c.family == family) for family in ("network", "inventory", "scenario")]
    for index, case in enumerate(examples):
        directory = args.output / case.name
        directory.mkdir()
        write_mps(case.lp, directory / "original.mps")
        objective = reference_objective(case)
        start = perf_counter()
        features, candidates, conflicts = plans(case.lp, case.metadata["blocks"], device.features)
        analysis_ms = (perf_counter() - start) * 1000
        unknown = {r for p in candidates for r in p.candidate.rule_ids if r not in versions}
        if unknown:
            raise RuntimeError(f"Rule IDs missing from registry: {unknown}")
        (directory / "analysis.json").write_text(json.dumps(dict(
            features=features, conflicts=conflicts, metadata=case.metadata, analysis_ms=analysis_ms,
            reference_objective=objective, candidates=[p.candidate.__dict__ for p in candidates]), indent=2))
        records = []
        for cap in args.budgets:
            ordering = np.random.default_rng(105 + index).permutation(len(candidates))
            for i in ordering:
                plan = candidates[i]
                record = execute(case.lp, plan.prepare, plan.candidate, directory / f"{cap:g}" / plan.candidate.name,
                                 args, device, objective, forced_limit=cap)
                records.append(dict(case=case.name, family=case.family, seed=case.seed,
                                    holdout=case.metadata["holdout"], **feature_record(features),
                                    **device.features, analysis_ms=analysis_ms,
                                    rule_ids="+".join(plan.candidate.rule_ids), **record))
                trials[case.family, bool(record["passes"])] += 1
        append_csv(args.output / "trials.csv", records)
        print(f"{case.name} {sum(row['passes'] for row in records)}/{len(records)} verified", flush=True)
    if not all(trials[family, True] for family in ("network", "inventory", "scenario")):
        raise RuntimeError("A family had no verified solutions")


def native_arguments(parser):
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--coupled-probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=2.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    native_arguments(parser)
    parser.add_argument("--budgets", type=float, nargs="+", default=(.2, 2.))
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
