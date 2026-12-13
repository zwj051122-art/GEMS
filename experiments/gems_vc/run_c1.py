"""Run the paired V100 NA1 weight/restart experiment and audit all iterates."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_vb"))
from observe import (analyze, fingerprint, load_checkpoints, original_metrics, products,
                     quality, read_mps, read_rows, reference, reform, write_mps)
from dataset import save


THRESHOLDS = (1e-4, 1e-6, 1e-8)
INTERVAL = 200
BUDGET = 30_000
PERIOD = 1_000


def pack(stream, *values, kind="<f8"):
    for value in values:
        np.asarray(value, dtype=kind).tofile(stream)


def pack_csr(stream, matrix):
    pack(stream, matrix.indptr, matrix.indices, kind="<i4")
    pack(stream, matrix.data)


def write_merit_model(path, base, model, structure, ref):
    with path.open("wb") as stream:
        m, n = base.a.shape
        mm, nn = model.a.shape
        pack(stream, [n, m, nn, mm, len(structure.tree) if structure else 0], kind="<i4")
        pack(stream, [ref, base.offset], base.cost, base.lo, base.hi, base.row_lo, base.row_hi)
        pack_csr(stream, base.a)
        if structure:
            groups = structure.column_group
            owners = []
            for bounds, merged in ((base.lo, model.lo), (base.hi, model.hi)):
                at = np.flatnonzero(bounds == merged[groups])
                owner = np.full(nn, n)
                np.minimum.at(owner, groups[at], at)
                owners.append(owner)
            pack(stream, groups, np.flatnonzero(structure.keep), *owners, structure.tree, kind="<i4")
            pack_csr(stream, base.a[structure.keep])
            pack_csr(stream, model.a)
            pack(stream, model.cost)


def probe(exe, mps, folder, settings, label, warmups=0, repeats=1, interval=INTERVAL):
    from os import environ
    env = {k: v for k, v in environ.items() if not k.startswith("GEMS_")}
    env.update(GEMS_MODE="C", GEMS_SC1_GEO="12", GEMS_SC1_RUIZ="10", GEMS_VB_EVAL=str(interval),
               GEMS_VB_ITERS=str(BUDGET), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", **settings)
    cmd = [str(exe), str(mps), str(warmups), str(repeats), "isolated", "120"]
    start = perf_counter()
    completed = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=120 * (warmups + repeats) + 60)
    wall_ms = (perf_counter() - start) * 1_000
    (folder / f"{label}.stdout").write_text(completed.stdout)
    (folder / f"{label}.stderr").write_text(completed.stderr)
    completed.check_returncode()
    data = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
    markers = [line.split(",") for line in completed.stderr.splitlines() if line.startswith("GEMS_S1,")]
    if len(data) != repeats + 1 or len(markers) != warmups + repeats or any(float(r[5]) != .998 for r in markers):
        raise ValueError(f"Invalid solver telemetry: {folder}/{label}")
    return data[0], data[1:], wall_ms


def threshold_fields(rows):
    merit = np.array([r["original_merit"] for r in rows])
    steps = np.array([r["iteration"] for r in rows])
    fields = {}
    for level in THRESHOLDS:
        label = f"1e{int(np.log10(level))}"
        success = merit <= level
        hits = np.flatnonzero(success)
        bad = np.flatnonzero(~success)
        fields[f"first_{label}"] = steps[hits[0]] if hits.size else None
        fields[f"stable_{label}"] = (steps[bad[-1] + 1] if bad.size else steps[0]) if success[-1] else None
        fields[f"exits_{label}"] = int(np.count_nonzero(success[:-1] & ~success[1:]))
    return fields


def audit_run(folder, base, model, recover, ref, final, interval=INTERVAL):
    records, col, row, bs, os = load_checkpoints(folder / "trace.bin")
    checks = read_rows(folder / "checks.csv")
    count = final["iterations"]
    if count != int(records[-1]["iteration"]) or len(records) != len(checks) + 1 or count != interval * len(checks):
        raise ValueError(f"Incomplete iterate sequence: {folder}")
    direct, transpose = products(base)
    model_adj = model.a.T.tocsr()
    rhs_bound = np.r_[model.row_lo[np.isfinite(model.row_lo)], model.row_hi[np.isfinite(model.row_hi)]]
    pnorm = 1. + np.max(abs(rhs_bound), initial=0.)
    dnorm = 1. + np.max(abs(model.cost), initial=0.)
    n, m = len(col), len(row)
    result, restarts = [], []
    errors = dict(max_native_primal_error=0., max_native_dual_error=0., max_b4_merit_error=0., max_restart_distance_error=0.)

    def original_state(px, py):
        x, y = px / col / bs, py / row / os
        return recover(dict(primal=x, dual=y, reduced_cost=model.cost - model_adj @ y))

    def merit(px, py):
        state = original_state(px, py)
        return original_metrics(base, state["primal"], state["dual"], ref, direct, transpose)

    with (folder / "dense.bin").open("rb") as dense, (folder / "restart_states.bin").open("rb") as events:
        for index, check in enumerate(checks, 1):
            c = records[index]
            x_scaled = np.fromfile(dense, "<f8", n * interval).reshape(-1, n)
            y_scaled = np.fromfile(dense, "<f8", m * interval).reshape(-1, m)
            slack = np.fromfile(dense, "<f8", n * interval).reshape(-1, n) * col / os
            if not np.array_equal(x_scaled[-1], c["x"]) or not np.array_equal(y_scaled[-1], c["y"]):
                raise ValueError(f"Dense capture disagrees with the check vector: {folder}/{index}")
            x, y = x_scaled / col / bs, y_scaled / row / os
            activity, reduced = (model.a @ x.T).T, model.cost - (model_adj @ y.T).T
            p_residual = np.max(abs(activity - np.clip(activity, model.row_lo, model.row_hi)), axis=1) / pnorm
            d_residual = np.max(abs(reduced - slack), axis=1) / dnorm
            if not np.isfinite(p_residual).all() or not np.isfinite(d_residual).all():
                raise ValueError(f"Non-finite residuals: {folder}/{index}")
            for key, calculated, traced in zip(("primal", "dual"), (p_residual, d_residual), c["metrics"]):
                label = f"max_native_{key}_error"
                errors[label] = max(errors[label], abs(calculated[-1] - traced))
            iteration = int(check["iteration"])
            weight, step = map(float, (check["weight_before"], check["step_before"]))
            if iteration != index * interval or (step, weight) != tuple(c["metrics"][4:6]):
                raise ValueError(f"Invalid window metadata: {folder}/{index}")
            reason = check["restart_reason"]
            start = (index - 1) * interval
            for delta, (px, py) in enumerate(zip(x_scaled, y_scaled), 1):
                at_check = delta == interval
                result.append(dict(iteration=start + delta, inner_iteration=int(check["inner"]) - interval + delta,
                                   relative_model_primal=p_residual[delta - 1], relative_model_dual=d_residual[delta - 1],
                                   base_step=step, weight=weight, primal_step=step / weight, dual_step=step * weight,
                                   native_check=at_check, restart=reason if at_check else "not evaluated",
                                   **merit(px, py)))
            if np.isfinite(float(check["merit"])):
                errors["max_b4_merit_error"] = max(errors["max_b4_merit_error"],
                                                  abs(float(check["merit"]) - result[-1]["original_merit"]))
            if reason != "none":
                event = int(np.fromfile(events, "<i4", 1)[0])
                anchor_x, anchor_y, pre_x, pre_y, after_x, after_y = [
                    np.fromfile(events, "<f8", width) for width in (n, m, n, m, n, m)]
                if (event != iteration or not np.array_equal(after_x, c["x"]) or not np.array_equal(after_y, c["y"])
                        or int(check["inner_after"]) != 0):
                    raise ValueError(f"Unexpected restart state: {folder}/{iteration}")
                for before, after, key in ((anchor_x, after_x, "primal"), (anchor_y, after_y, "dual")):
                    dist = np.linalg.norm(after - before)
                    relative = abs(dist - float(check[key + "_distance"])) / max(1., dist)
                    errors["max_restart_distance_error"] = max(errors["max_restart_distance_error"], relative)
                restarts.append(dict(iteration=event, reason=reason,
                                     **{f"{prefix}_merit": merit(px, py)["original_merit"] for prefix, px, py in
                                        (("anchor", anchor_x, anchor_y), ("pre_current", pre_x, pre_y), ("post_current", after_x, after_y))},
                                     weight_before=weight, weight_after=float(check["weight_after"])))
        if dense.read(1) or events.read(1):
            raise ValueError(f"Unparsed trajectory bytes: {folder}")
    if max(errors.values()) > 1e-8:
        raise ValueError(f"Trajectory audit failed: {folder}: {errors}")
    for event in restarts:
        at = event["iteration"]
        event["next_proximal_merit"] = result[at]["original_merit"]
        event["common_merit_jump_next"] = event["next_proximal_merit"] / max(event["post_current_merit"], 1e-300)
    with gzip.open(folder / "iterates.csv.gz", "wt", newline="", compresslevel=3) as stream:
        writer = csv.DictWriter(stream, list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    restored = recover(final)
    verified = quality(base, restored, ref)
    audited = merit(records[-1]["x"], records[-1]["y"])
    terminal = original_state(records[-1]["x"], records[-1]["y"])
    if any(not np.allclose(terminal[key], restored[key], rtol=1e-13, atol=1e-13) for key in ("primal", "dual")):
        raise ValueError(f"Checkpoint does not match postsolve state: {folder}")
    return (dict(**verified, **threshold_fields(result), **errors, **audited, initial_weight=records[0]["metrics"][5],
                 weight_min=min(r["weight"] for r in result), weight_max=max(r["weight"] for r in result),
                 restarts=len(restarts), checkpoints_bitwise=len(checks)), restarts)


def main(args):
    output = args.output
    output.mkdir(parents=True)
    base_path = output / "original.mps"
    base_path.write_bytes(args.original.read_bytes())
    base = read_mps(base_path)
    structure = analyze(base, "NA1", 5)
    merged, recover, _ = reform(base, "NA1", structure)
    merged_path = output / "NA1.mps"
    write_mps(merged, merged_path)
    ref = reference(base, "scenario")
    routes = {"original": (base, base_path, lambda r: r, None), "NA1": (merged, merged_path, recover, structure)}
    discovered, rows, events = {}, [], []
    for route, (model, mps, restore, mapping) in routes.items():
        warm = output / f"{route}-calibration"
        warm.mkdir()
        merit_path = warm / "merit.bin"
        write_merit_model(merit_path, base, model, mapping, ref)
        setup, [calibration], _ = probe(args.control, mps, warm, {"GEMS_VB_TRACE": str(warm / "trace.bin")}, "native")
        if not calibration["optimal"] or not setup["pc"] or setup["presolve"] or setup["asb"]:
            raise ValueError(f"Invalid calibration: {route}")
        checkpoints, *_ = load_checkpoints(warm / "trace.bin")
        discovered[route] = float(checkpoints[0]["metrics"][5])

    weight_modes = {"A1": {}, "A2": {"GEMS_VC_FIXED_WEIGHT": "1"}, "A3": {"GEMS_VC_CLAMP_WEIGHT": "1"},
                    "A4": {"GEMS_VC_FIXED_WEIGHT": str(discovered["original"])},
                    "A5": {"GEMS_VC_FIXED_WEIGHT": str(discovered["NA1"])}}
    restart_modes = dict(B1="native", B2="off", B3="periodic", B4="merit")
    configs = [(a, b, PERIOD, {}) for a in weight_modes for b in (restart_modes if a in ("A1", "A2", "A3") else ("B1",))]
    if args.smoke:
        configs = [("A1", "B1", PERIOD, {}), ("A1", "B4", PERIOD, {})]
    else:
        configs.extend(("A1", "B3", period, {}) for period in (200, 400))
        configs.extend(("A1", "B1", PERIOD, {"GEMS_VC_INITIAL_WEIGHT": str(weight)}) for weight in (.1, 10.))
    for a, b, period, extra in configs:
        for route, (model, mps, restore, _) in routes.items():
            run_id = f"{route}-{a}-{b}"
            if period != PERIOD:
                run_id += f"-period{period}"
            if extra:
                run_id += "-initial" + extra["GEMS_VC_INITIAL_WEIGHT"]
            folder = output / run_id
            folder.mkdir()
            policy = dict(GEMS_VC_RESTART=restart_modes[b], GEMS_VC_PERIOD=str(period), **weight_modes[a], **extra)
            if b == "B4":
                policy["GEMS_VC_MERIT_MODEL"] = str(output / f"{route}-calibration" / "merit.bin")
            capture = dict(GEMS_VB_TRACE=str(folder / "trace.bin"), GEMS_VB_DENSE=str(folder / "dense.bin"),
                           GEMS_VC_CHECKS=str(folder / "checks.csv"), GEMS_VC_RESTART_STATES=str(folder / "restart_states.bin"))
            setup, [final], _ = probe(args.probe, mps, folder, {**policy, **capture}, "dense")
            quality_values, restart_events = audit_run(folder, base, model, restore, ref, final)
            _, timing, cold_wall = probe(args.probe, mps, folder, policy, "no-trace", warmups=1, repeats=3)
            for result in timing:
                for key in ("iterations", "termination", "primal", "dual", "reduced_cost"):
                    if result[key] != final[key]:
                        raise ValueError(f"Tracing perturbed native solve: {run_id}/{key}")
            if a == "A1" and b == "B1" and not extra:
                baseline, *_ = load_checkpoints(output / f"{route}-calibration" / "trace.bin")
                patched, *_ = load_checkpoints(folder / "trace.bin")
                fields = ("iteration", "inner", "x", "y")
                if any(not np.array_equal(baseline[key], patched[key]) for key in fields):
                    raise ValueError(f"Patched solver changed the V1-B native trajectory: {route}")
                if not np.array_equal(baseline["metrics"][:, :6], patched["metrics"][:, :6]):
                    raise ValueError(f"Patched solver changed the V1-B check numbers: {route}")
            rows.append(dict(run_id=run_id, route=route, weight_policy=a, restart_policy=b, period=period,
                             sensitivity=bool(extra) or period != PERIOD, original_sha256=fingerprint(base_path),
                             model_sha256=fingerprint(mps), reference=ref, n_stop=final["iterations"],
                             terminal_status=final["termination"], optimal=final["optimal"], check_interval=INTERVAL,
                             trace_api_ms=final["api_wall_ms"], untimed_diagnostic_process_ms=cold_wall,
                             no_trace_api_median_ms=np.median([r["api_wall_ms"] for r in timing]), **quality_values))
            events.extend(dict(run_id=run_id, **r) for r in restart_events)
            save(output / "summary.csv", rows)
            save(output / "restarts.csv", events)
            print(run_id, final["termination"], final["iterations"], quality_values["first_1e-6"],
                  quality_values["stable_1e-6"], quality_values["restarts"], flush=True)
            if not args.keep_raw:
                subprocess.run(["zstd", "-T1", "-q", "--rm", str(folder / "dense.bin")], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "control", "original", "output"):
        ap.add_argument("--" + key, required=True, type=lambda p: Path(p).resolve())
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    main(ap.parse_args())
