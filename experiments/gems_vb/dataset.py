"""Join uninstrumented timings with measured operator and convergence features."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)))
        out.writeheader()
        out.writerows(rows)


def num(row, key, default=0.):
    value = row.get(key)
    return float(value) if value not in (None, "") else default


def spectrum_map(directory):
    return {(r["spectrum_id"], r["stage"]): r for r in read(directory / "spectra.csv")}


def spectral_features(spec, spectrum_id):
    fields = ("sigma1", "sigma2", "relative_gap", "condition_effective", "near_zero_1e6", "row_l2_q05",
              "row_l2_q95", "col_l2_q05", "col_l2_q95")
    result = {}
    for stage in ("unscaled", "before_pc", "norm_input"):
        row = spec[spectrum_id, stage]
        for key in fields:
            result[f"{stage}_{key}"] = num(row, key)
    result["spectral_feature_ms"] = num(spec[spectrum_id, "norm_input"], "feature_ms")
    return result


def stages(row, wall, api, step, prep, recover, read_ms, solved, count, status):
    # The API remainder per iteration includes scaling and fixed API work, as
    # established by the separate instrumented trace. Observed phases sum to wall.
    init = max(0., wall-api)+step
    remainder = max(0., api-step)
    return dict(input_ms=read_ms, preparation_ms=prep, initialization_ms=init,
                iteration_ms=remainder/max(1., count), iterations=count,
                recovery_ms=recover, total_ms=read_ms+prep+wall+recover, api_ms=api,
                verified=solved, censored=status=="5", terminal_status=status,
                trace_iterations=num(row,"iterations"), trace_loop_ms=num(row,"trace_loop_ms"))


def common(run, family, comparison_base, split, case_key):
    return dict(case=case_key, family=family, split=split, seed=run["seed"], route=run["route"],
                baseline_route=comparison_base, input_sha256=run["baseline_sha256"],
                matrix_sha256=run["model_sha256"], backend=run["backend"],
                initializer=run["initializer"], model_rows=num(run,"model_rows"),
                model_cols=num(run,"model_cols"), model_nnz=num(run,"model_nnz"), row_max_nnz=num(run,"row_max_nnz"))


def original_group(run):
    # Explicit and recurrence-source records generated from one stock LP are
    # kept together even when their actual MPS bytes differ.
    if run["case"].startswith(("inventory-t", "recurrence-t")):
        return run["case"].replace("recurrence-t", "inventory-t", 1)
    return run["baseline_sha256"]


def merge_v1(root, old_file):
    specs = spectrum_map(root)
    historical = defaultdict(list)
    for row in read(old_file):
        if row["session"] == "cold":
            historical[row["case"], row["route"]].append(row)
    for run in read(root / "runs.csv"):
        case, route = run["case"], run["route"]
        old = historical[case, route]
        if not old:
            raise ValueError(f"Missing V1-A timings for {case}/{route}")
        def value(key):
            return median(num(row,key) for row in old)
        stats = stages(run, value("native_ms"), value("api_ms"), value("step_ms"),
                       sum(value(k) for k in ("rule_analysis_ms","reform_ms","export_ms")),
                       value("primal_recovery_ms")+value("solution_verify_ms"), value("host_parse_ms"),
                       all(x["passes"]=="True" for x in old), value("iterations"), old[0]["status"])
        yield dict(**common(run, run["family"], "coupled_base" if route=="B3" else "base", run["split"], case),
                   original_group=original_group(run), timing_source="v1a_uninstrumented",
                   topology="unknown", blocks=value("blocks"), orig_nnz=value("nnz"),
                   max_coupling_row_nnz=value("max_coupling_row_nnz"),
                   row_reordered=old[0]["layout_rows_reordered"]=="True", **stats,
                   **spectral_features(specs, run["spectrum_id"]))


def merge_b3(root, b3_file):
    specs = spectrum_map(root)
    history = {(r["case"],r["mode"]):r for r in read(b3_file)}
    for run in read(root / "runs.csv"):
        old = history[run["case"], "csr" if run["route"]=="base" else "fused"]
        cpu_verify = num(old, "verify_ms")
        stats = stages(run, num(old,"end_to_end_ms")-cpu_verify, num(old,"api_wall_ms"), num(run,"initial_spectral_ms"),
                       num(run,"geometry_analysis_ms") if run["route"]=="B3" else 0., cpu_verify, num(run,"geometry_input_ms"),
                       old["passes"]=="True", num(old,"iterations"), old["status"])
        yield dict(**common(run,"coupling","base",run["split"],run["case"]),
                   original_group=original_group(run), timing_source="iv_b3_uninstrumented",
                   topology=old["topology"], blocks=num(old,"blocks"), orig_nnz=num(old,"nnz"),
                   max_coupling_row_nnz=num(run,"geometry_max_coupling_nnz"), row_reordered=False, **stats,
                   **spectral_features(specs,run["spectrum_id"]))


def build(args):
    rows = list(merge_v1(args.main, args.history)) + list(merge_b3(args.geometry,args.b3))
    membership = defaultdict(set)
    for row in rows:
        membership[row["original_group"]].add(row["split"])
    if any(len(labels) != 1 for labels in membership.values()):
        raise ValueError("Original MPS digest leakage across partitions")
    for row in rows:
        row["delta_nnz"] = row["model_nnz"]-row["orig_nnz"]
    save(args.output, rows)
    print(f"{len(rows)} execution routes across {len({r['case'] for r in rows})} LPs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("main","history","geometry","b3","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    build(parser.parse_args())
