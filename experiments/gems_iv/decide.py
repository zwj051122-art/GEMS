"""Execute a verified, measured candidate selection on an input LP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from predict import load_rows, predict, savecsv
from rules import registry, take
from runtime import Device, execute
from suite import feature_record, native_arguments, plans, reference_objective
from benchmarks import suite_cases
from lp import read_mps, write_mps


FALLBACK = "original_cpu_highs"
ORIGINAL_GPU = "original_csr_power_iteration"


def observe(args, source, directory, device, bundle, policy, blocks=None, reference=None, force_failure=False):
    directory.mkdir(parents=True)
    started = perf_counter()
    original = read_mps(source)
    features, candidates, conflicts = plans(original, blocks, device.features)
    by_name = {p.candidate.name: p for p in candidates}
    book = registry()
    fallback = by_name[FALLBACK]
    calibrated = (device.features["gpu_name"] in bundle["gpu_names"]
                  and args.limit in bundle["native_limits_s"])
    estimates = []
    if calibrated:
        for plan in candidates:
            c = plan.candidate
            if policy == "gpu" and c.backend == "highs":
                continue
            score = predict(bundle, dict(**feature_record(features), **device.features, limit_s=args.limit,
                                         candidate=c.name, backend=c.backend))
            if args.memory_mib is not None and score["memory_mib"] > args.memory_mib:
                continue
            risk = .25 * (args.limit * 1000 + 1000) * (1 - score["quality_probability"])
            estimates.append(dict(candidate=c.name, rule_ids=c.rule_ids, reason=c.reason,
                                  predicted_score=score["restricted_ms"] + risk, **score))
    estimates.sort(key=lambda item: (item["predicted_score"], item["candidate"]))
    if estimates:
        chosen_reason = "ranked_then_measured"
        first_score = estimates[0]["predicted_score"]
        cutoff = max(first_score * 2, first_score + 15)
        shortlist = [row["candidate"] for row in estimates[:args.shortlist] if row["predicted_score"] <= cutoff]
    else:
        chosen_reason = "uncalibrated_target_or_no_candidate_within_memory_budget"
        shortlist = [FALLBACK]
    if force_failure:
        shortlist = [next(c["candidate"] for c in estimates if by_name[c["candidate"]].candidate.backend != "highs")]
    planning_ms = (perf_counter() - started) * 1000
    measurements = []

    def attempt(plan, name, limit=None):
        try:
            return execute(original, plan.prepare, plan.candidate, directory / name,
                           args, device, reference, forced_limit=limit)
        except (ValueError, RuntimeError, OSError) as error:
            return dict(candidate=plan.candidate.name, status=str(error), passes=False)

    for name in shortlist:
        measurements.append(attempt(by_name[name], name, 1e-6 if force_failure else None))
    accepted = [row for row in measurements if row["passes"]]
    if not accepted and FALLBACK not in shortlist:
        chosen_reason = "shortlist_failed_original_problem_verification"
        measurements.append(attempt(fallback, "fallback"))
        accepted = [row for row in measurements if row["passes"]]
    best = min(accepted, key=lambda item: item["time_ms"]) if accepted else None
    elapsed = (perf_counter() - started) * 1000
    record = dict(policy=policy, calibrated=calibrated, input=str(source), decision_reason=chosen_reason,
                  planning_ms=planning_ms, wall_ms=elapsed, shortlist=shortlist,
                  candidates=estimates, trials=measurements, selected=best,
                  identified=feature_record(features), conflicts=conflicts,
                  rules={key: book[key]["certificate"] for c in estimates for key in c["rule_ids"]})
    (directory / "decision.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def run_suite(args, device, bundle):
    args.output.mkdir(parents=True)
    reference_data = load_rows(args.oracle) if args.oracle else []
    records = []
    for case in (case for case in suite_cases() if case.metadata["holdout"]):
        folder = args.output / case.name
        folder.mkdir()
        source = folder / "original.mps"
        write_mps(case.lp, source)
        reference = reference_objective(case)
        for policy in ("any", "gpu"):
            result = observe(args, source, folder / policy, device, bundle, policy, reference=reference)
            selected = result["selected"]
            if selected is None:
                raise ValueError(f"Portfolio failed original LP {case.name} {policy}")
            eligible = {r["candidate"]: float(r["time_ms"]) for r in reference_data if r["case"] == case.name
                        and float(r["limit_s"]) == args.limit and r["passes"] == "True"
                        and (policy == "any" or r["backend"] != "highs")}
            fastest = min(eligible, key=eligible.get) if eligible else None
            records.append(dict(case=case.name, family=case.family, policy=policy,
                                first=result["shortlist"][0], count=len(result["trials"]),
                                selected=selected["candidate"], oracle=fastest,
                                oracle_ms=eligible.get(fastest), selected_comparison_ms=eligible.get(selected["candidate"]),
                                original_gpu_comparison_ms=eligible.get(ORIGINAL_GPU),
                                original_cpu_comparison_ms=eligible.get(FALLBACK),
                                planning_ms=result["planning_ms"], portfolio_wall_ms=result["wall_ms"],
                                selected_ms=selected["time_ms"], reason=result["decision_reason"],
                                primal_residual=selected["primal_residual"], dual_residual=selected["dual_residual"],
                                relative_gap=selected["relative_gap"]))
            print(f"{case.name} {policy} {selected['candidate']}", flush=True)
    savecsv(args.output / "decisions.csv", records)
    model = next(case for case in suite_cases() if case.family == "inventory" and case.lp.a.shape[0] == 512)
    control = args.output / "forced-timeout.mps"
    write_mps(model.lp, control)
    result = observe(args, control, args.output / "forced-fallback", device, bundle, "gpu", force_failure=True)
    if (len(result["trials"]) != 2 or result["trials"][0]["passes"]
            or result["selected"] is None or result["selected"]["candidate"] != FALLBACK):
        raise RuntimeError("The forced limit did not exercise the original-model fallback")

    permutation = np.random.default_rng(733)
    rows, cols = (permutation.permutation(size) for size in model.lp.a.shape)
    source = args.output / "permuted-prefix.mps"
    write_mps(take(model.lp, rows, cols), source)
    result = observe(args, source, args.output / "permutation", device, bundle, "gpu")
    if result["selected"] is None or result["identified"]["cumulative_periods"] != model.lp.a.shape[0]:
        raise RuntimeError("The automatic GPU route failed the permuted-prefix check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    native_arguments(parser)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=lambda x: Path(x).resolve(strict=True))
    inputs.add_argument("--benchmarks", action="store_true")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--memory-mib", type=float)
    parser.add_argument("--shortlist", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--policy", choices=("any", "gpu"), default="any")
    args = parser.parse_args()
    args.output = args.output.resolve()
    hardware = Device()
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if args.benchmarks:
        run_suite(args, hardware, model)
    else:
        result = observe(args, args.input, args.output, hardware, model, args.policy, args.blocks)
        if result["selected"] is None:
            raise SystemExit("Every attempted solution failed original-problem verification")
        print(json.dumps(result["selected"], indent=2))
