"""Collect real solver spectra, checkpoint trajectories and mechanism controls."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "gems_v"))
from v1a import ROUTES, analyze, elapsed, reform
from benchmarks import scenario_case
from check_spectrum import read_csr
from lp import quality, read_mps, write_mps
from r3 import materialize as cumulative_model, recognize
from robustness import block_case
from rules import analyze as analyze_rules, materialize, ordered
from run_s1 import call
from runtime import highs_solve
from spectra import distribution, spectral_summary


PROFILES = {"default": ("isolated", 12, 10, True), "ruiz_pc": ("isolated", 0, 10, True),
            "pc_only": ("isolated", 0, 0, True), "ruiz_only": ("no_pc", 0, 10, True),
            "unscaled": ("no_pc", 0, 0, False)}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append(path, rows):
    if not rows:
        return
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        if not exists:
            w.writeheader()
        w.writerows(rows)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reference(lp, family):
    block = ordered(lp) if family in ("inventory", "recurrence") else None
    model = cumulative_model(block.model, "recurrence") if block else lp
    result = highs_solve(model, 90.)
    if not result["optimal"]:
        raise ValueError("Independent HiGHS reference failed")
    return float(model.cost @ result["primal"] + model.offset)


def load_checkpoints(path):
    with path.open("rb") as f:
        n, m = np.fromfile(f, "<i4", 2)
        bounds, objective = np.fromfile(f, "<f8", 2)
        col = np.fromfile(f, "<f8", n)
        row = np.fromfile(f, "<f8", m)
        dtype = np.dtype([("iteration", "<i4"), ("inner", "<i4"), ("metrics", "<f8", (7,)),
                          ("x", "<f8", (n,)), ("y", "<f8", (m,))])
        records = np.fromfile(f, dtype)
        if f.read(1):
            raise ValueError(f"Invalid binary checkpoint size: {path}")
    return records, col, row, bounds, objective


ORIGINAL_METRICS = ("original_primal", "original_projected_stationarity", "original_dual_legality",
                    "original_relative_gap", "original_objective_error", "original_merit")


def products(lp):
    cumulative = recognize(lp)
    if cumulative is not None and cumulative.original_form == "explicit":
        return np.cumsum, lambda v: np.cumsum(v[::-1])[::-1]
    return lp.a.__matmul__, lp.a.T.tocsr().__matmul__


def original_metrics(lp, x, dual, ref, ax_product, transpose):
    ax = ax_product(x)
    primal = max(0., np.max(lp.lo - x), np.max(x - lp.hi), np.max(lp.row_lo - ax), np.max(ax - lp.row_hi))
    y = np.where(np.isneginf(lp.row_lo), np.minimum(dual, 0), dual)
    y = np.where(np.isposinf(lp.row_hi), np.maximum(y, 0), y)
    reduced = lp.cost - transpose(y)
    projected = np.max(abs(x - np.clip(x - reduced, lp.lo, lp.hi)))
    scale = max(1., abs(ref))
    dual_lower = (lp.row_lo[y > 0] @ y[y > 0] + lp.row_hi[y < 0] @ y[y < 0] + lp.lo[reduced > 0] @ reduced[reduced > 0]
                  + lp.hi[reduced < 0] @ reduced[reduced < 0] + lp.offset)
    obj = lp.cost @ x + lp.offset
    gap, err = abs(obj-dual_lower)/scale, abs(obj-ref)/scale
    legal = np.max(abs(y-dual))
    return dict(zip(ORIGINAL_METRICS, map(float, (primal, projected, legal, gap, err, max(primal, projected, legal, gap, err)))))


def checkpoints(path, original, transformed, recover, ref, output, meta):
    records, col, row, bounds, objective = load_checkpoints(path)
    original_product, original_transpose = products(original)
    _, transformed_transpose = products(transformed) if transformed is not original else (original_product, original_transpose)
    finite_scale = np.isfinite(col).all() and np.isfinite(row).all() and np.all(col > 0) and np.all(row > 0)
    if not finite_scale or bounds <= 0 or objective <= 0:
        raise ValueError(f"Invalid scaling record: {path}")
    rows = []
    first = {f"first_original_{t}": None for t in ("1e4", "1e6", "1e8")}
    for event in records:
        x = event["x"]/col/bounds
        dual = event["y"]/row/objective
        raw = dict(primal=x, dual=dual, reduced_cost=transformed.cost - transformed_transpose(dual))
        restored = recover(raw)
        metric = original_metrics(original, restored["primal"], restored["dual"], ref, original_product, original_transpose)
        iteration = int(event["iteration"])
        for name, threshold in zip(first, (1e-4, 1e-6, 1e-8)):
            if first[name] is None and metric["original_merit"] <= threshold:
                first[name] = iteration
        native = dict(zip(("native_primal", "native_dual", "native_gap", "fixed_point_error", "step", "weight", "loop_ms"),
                          event["metrics"]))
        rows.append(dict(**meta, iteration=iteration, inner=int(event["inner"]), **native, **metric,
                         x_scaled_l2=float(np.linalg.norm(event["x"])), dual_scaled_l2=float(np.linalg.norm(event["y"])),
                         original_x_l2=float(np.linalg.norm(restored["primal"])),
                         original_y_l2=float(np.linalg.norm(restored["dual"]))))
    append(output / "trajectories.csv", rows)
    scaling = dict(**distribution(col, "col_scale"), **distribution(row, "row_scale"),
                   bound_scale=bounds, objective_scale=objective)
    return len(rows), first, scaling, restored, metric


class Collector:
    def __init__(self, args):
        self.args = args
        self.out = args.output.resolve()
        self.out.mkdir(parents=True)
        self.cache = {}

    def run(self, case, group, seed, split, family, original, src, route, model, path, recover, ref,
            backend="csr", library="scan", local_rows=None, initializer="A", profile="default",
            detailed=False, limit=12., eval_frequency=None, offline=None, geometry=None, weight_control=None,
            dense=False):
        run_id = f"{case}/{route}-{profile}-{initializer}" + (f"-e{eval_frequency}" if eval_frequency else "")
        if weight_control:
            run_id += "-" + weight_control
        directory = self.out / run_id
        directory.mkdir(parents=True)
        for k in tuple(os.environ):
            if k.startswith("GEMS_"):
                os.environ.pop(k)
        native_profile, geo, ruiz, bound = PROFILES[profile]
        os.environ.update(GEMS_VB_TRACE=str(directory / "trace.bin"), GEMS_SC1_GEO=str(geo), GEMS_SC1_RUIZ=str(ruiz))
        if not bound:
            os.environ["GEMS_VB_NO_BOUND_SCALE"] = "1"
        if eval_frequency:
            os.environ["GEMS_VB_EVAL"] = str(eval_frequency)
        if weight_control:
            os.environ["GEMS_VB_WEIGHT_CONTROL"] = weight_control
        if dense:
            os.environ["GEMS_VB_DENSE"] = str(directory / "dense.bin")
        if backend == "fused":
            os.environ.update(GEMS_B2_COORD="fused", GEMS_B2_LOCAL_ROWS=str(local_rows))
        if backend == "scan":
            os.environ["GEMS_R2_SCAN"] = "1"
        identity = fingerprint(path)
        key = (identity, profile, detailed)
        probe = self.args.coupled_probe if library == "coupled" else self.args.probe
        if key not in self.cache:
            dump = directory / "matrices"
            dump.mkdir()
            if detailed:
                os.environ["GEMS_VB_SCALE_STAGES"] = "1"
        else:
            dump = None
        setup, results, steps, wall = call(probe, path, native_profile, initializer, 0, 1, limit,
                                          directory / "native", offline=offline, dump=dump)
        # Reset the diagnostic variables before all subsequent solve invocations.
        step = steps[0]
        marker = f"GEMS_B2_COORD,fused,{local_rows}" if backend == "fused" else f"GEMS_R2,{backend},"
        lines = (directory / "native.stderr").read_text().splitlines()
        if step is None or sum(s.startswith(marker) for s in lines) != 1:
            raise ValueError(f"Missing backend or step telemetry in {run_id}")
        spectrum_ms = 0.
        if dump:
            entries, all_values = [], {}
            start = perf_counter()
            for binary in sorted(dump.glob("*.csr")):
                matrix = read_csr(binary)
                stats, values = spectral_summary(matrix)
                entries.append(dict(spectrum_id=run_id, matrix_sha256=identity, profile=profile, stage=binary.stem, **stats))
                all_values[binary.stem] = values
            if set(all_values) != {"before_pc", "norm_input", "unscaled"} | ({"before_ruiz"} if detailed else set()):
                raise ValueError(f"Missing scaling captures in {run_id}: {set(all_values)}")
            pre, final = read_csr(dump / "before_pc.csr"), read_csr(dump / "norm_input.csr")
            if not np.array_equal(pre.indptr, final.indptr) or not np.array_equal(pre.indices, final.indices):
                raise RuntimeError(f"Solver changed the normalized CSR pattern in {run_id}")
            r = np.asarray(abs(pre).sum(axis=1)).ravel()
            c = np.asarray(abs(pre).sum(axis=0)).ravel()
            expected = (pre.data / np.repeat(np.sqrt(np.where(r < 1e-12, 1., r)), np.diff(pre.indptr))
                        / np.sqrt(np.where(c < 1e-12, 1., c))[pre.indices]) if setup["pc"] else pre.data
            scaling_error = float(np.max(abs(expected-final.data), initial=0.))
            if scaling_error > 1e-10:
                raise ValueError(f"PC scaling mismatch in {run_id}: {scaling_error}")
            spectrum_ms = 1000*(perf_counter()-start)
            for item in entries:
                item["feature_ms"] = spectrum_ms
                item["pc_formula_error"] = scaling_error
            append(self.out / "spectra.csv", entries)
            np.savez_compressed(directory / "singular_values.npz", **all_values)
            self.cache[key] = (run_id, all_values["norm_input"][0], spectrum_ms)
            # Preserve actual stage matrices for the dedicated mechanism campaign.
            if not detailed:
                for binary in dump.glob("*.csr"):
                    binary.unlink()
        spec_id, sigma1, feature_ms = self.cache[key]
        trace_ms = float(next(s.split(",")[1] for s in lines if s.startswith("GEMS_VB_LOOP,")))
        frequency = int(next(s.split(",")[2] for s in lines if s.startswith("GEMS_VB_SETUP,")))
        meta = dict(case=case, group=group, family=family, seed=seed, split=split, route=route,
                    run_id=run_id, profile=profile, initializer=initializer)
        count, first, scaling, final_snapshot, _ = checkpoints(
            directory / "trace.bin", original, model, recover, ref, self.out, meta)
        final = results[0]
        final_solution, recovery_ms = elapsed(recover, final)
        verified, verify_ms = elapsed(quality, original, final_solution, ref)
        delta_x = float(np.max(abs(np.asarray(final_solution["primal"])-final_snapshot["primal"])))
        row = dict(**meta, baseline_sha256=src, spectrum_id=spec_id, model_sha256=identity, backend=backend,
                   model_rows=model.a.shape[0], model_cols=model.a.shape[1], model_nnz=model.a.nnz,
                   row_max_nnz=int(np.diff(model.a.indptr).max()), reference=ref, geo=geo, ruiz=ruiz, pc=setup["pc"],
                   alpha=setup["alpha"], bound_scaling=bound, evaluation_interval=frequency,
                   iterations=final["iterations"], status=final["termination"], limit_s=limit,
                   initial_step=float(step[4]), step_route=step[1], power_iterations=int(step[2]),
                   initial_spectral_ms=float(step[5]), pc_guard_ms=float(step[7]),
                   trace_solver_wall_ms=wall, trace_api_ms=final["api_wall_ms"], trace_loop_ms=trace_ms,
                   spectrum_extraction_ms=feature_ms, checkpoints=count, final_x_snapshot_error=delta_x,
                   recovery_ms=recovery_ms, verify_ms=verify_ms, **first, **scaling, **verified)
        if geometry:
            row.update(geometry)
        if weight_control:
            row["weight_control"] = weight_control
        append(self.out / "runs.csv", [row])
        return row, sigma1


def previous_input(case, root, large):
    if case.startswith("archived-"):
        return large / (case.removeprefix("archived-") + "-explicit.mps")
    return root / case / "original.mps"


def mechanism(args, collector):
    source_dir = collector.out / "models"
    source_dir.mkdir()
    for seed in (7933, 2027, 3091, 4153, 5147, 6211, 7919):
        case = scenario_case(32, 5, seed)
        source = (args.v1 / case.name / "original.mps") if seed == 7933 else source_dir / (case.name + ".mps")
        if seed != 7933:
            write_mps(case.lp, source)
        base = read_mps(source)
        ref = reference(base, "scenario")
        detected = analyze(base, "NA1", 5)
        merged, recover, _ = reform(base, "NA1", detected)
        target = source_dir / (case.name + "-NA1.mps")
        write_mps(merged, target)
        profiles = tuple(PROFILES) if seed == 7933 else ("default",)
        for profile in profiles:
            for route, model, path, restore in (("base", base, source, lambda r:r), ("NA1", merged, target, recover)):
                collector.run(case.name, "mechanism", seed, "counterexample" if seed == 7933 else "check_seed", "scenario",
                              base, fingerprint(source), route, model, path, restore, ref, profile=profile,
                              detailed=seed == 7933, limit=12.)
        if seed == 7933:
            for route, model, path, restore in (("base", base, source, lambda r:r), ("NA1", merged, target, recover)):
                collector.run(case.name, "mechanism", seed, "counterexample", "scenario", base, fingerprint(source),
                              route, model, path, restore, ref, initializer="C", detailed=True, limit=12.)
                collector.run(case.name, "mechanism", seed, "counterexample", "scenario", base, fingerprint(source),
                              route, model, path, restore, ref, initializer="C", detailed=True, limit=12., eval_frequency=20)
        print(case.name, "mechanism complete", flush=True)


def main_campaign(args, collector):
    historical = defaultdict(dict)
    for r in read_rows(args.v1 / "trials.csv"):
        if r["session"] == "cold":
            historical[r["case"]][r["route"]] = r
    for case, rows in historical.items():
        source = previous_input(case, args.v1, args.large)
        base = read_mps(source)
        old = rows["base"]
        sha = fingerprint(source)
        if sha != old["source_sha256"]:
            raise ValueError(f"Input fingerprint differs for {case}")
        ref = reference(base, old["family"])
        for route, r in rows.items():
            library, backend, init = ROUTES[route]
            detected = analyze(base, route, int(old["blocks"]))
            changed, recover, local_rows = reform(base, route, detected)
            path = source if changed is base else args.v1 / case / f"{route}.mps"
            result, _ = collector.run(case, "v1a", int(old["seed"]), old["split"], old["family"], base, sha,
                                    route, changed, path, recover, ref, backend=backend,
                                    library="scan" if library == "r2" else library, local_rows=local_rows,
                                    initializer=init or detected, limit=float(r["limit_s"]))
            if not result["passes"] and result["status"] != 5:
                raise ValueError(f"Original problem validation failed for {case} {route}")
        print(case, "historical routes captured", flush=True)


def weight_campaign(args, collector):
    case="scenario-d32-s5-seed7933"
    source=args.v1/case/"original.mps"
    base=read_mps(source)
    merged,restore,_=reform(base,"NA1",analyze(base,"NA1",5))
    target=collector.out/"NA1.mps"
    write_mps(merged,target)
    ref=reference(base,"scenario")
    for mode in ("adaptive","fixed_one","clamp_1e2"):
        for route, model, path, mapping in (("base",base,source,lambda r:r),("NA1",merged,target,restore)):
            row,_=collector.run(case,"weight",7933,"counterexample","scenario",base,fingerprint(source),route,model,
                                path,mapping,ref,initializer="C",detailed=True,weight_control=mode,limit=12.)
            if not row["passes"] and row["status"]!=5:
                raise RuntimeError(f"Weight control failed validation: {mode}/{route}")
            print(mode,route,row["iterations"],row["passes"],flush=True)


def geometry_campaign(args, collector):
    selected = (("train", 241, 16, 64, "0.08"), ("train", 241, 32, 128, "0.08"),
                ("holdout", 1621, 24, 128, "0.12"), ("holdout", 1621, 32, 96, "0.12"))
    for split, seed, k, w, rho in selected:
        for top in ("concentrated", "dispersed", "chain", "global", "irregular"):
            case = f"{split}-seed{seed}-k{k}-w{w}-rho{rho}-{top}"
            source = args.b3 / case / "original.mps"
            base, read_ms = elapsed(read_mps, source)
            detected, analysis_ms = elapsed(analyze, base, "B3", k)
            if detected is None:
                raise ValueError(f"B3 geometry eligibility failed: {case}")
            geometric_features = dict(geometry_analysis_ms=analysis_ms, geometry_input_ms=read_ms,
                                      geometry_max_coupling_nnz=detected[1])
            with np.load(args.b3 / case / "known_optimal.npz") as f:
                ref = float(f["objective"])
            for route, backend in (("base", "csr"), ("B3", "fused")):
                collector.run(case, "geometry", seed, split, "coupling", base, fingerprint(source), route, base, source,
                              lambda r:r, ref, backend=backend, library="coupled", local_rows=k*w//2,
                              initializer="D", limit=.6, geometry=geometric_features)
            print(case, "geometry captured", flush=True)


def composition_campaign(args, collector):
    for sizes in ((23, 48), (64, 128), (40, 96, 160)):
        for seed in (2081, 9011):
            case = "blocks-" + "x".join(map(str, sizes)) + f"-s{seed}"
            lp = block_case(sizes, seed)
            analysis = analyze_rules(lp)
            formulation = next(c for c in analysis.candidates if c.name == "recurrence_csr_sc1_sign_certificate")
            prepared = materialize(lp, analysis, formulation)
            base, trans = (collector.out / f"{case}-{r}.mps" for r in ("base", "recurrence"))
            write_mps(lp, base)
            write_mps(prepared.lp, trans)
            ref = reference(lp, "block_inventory")
            sha = fingerprint(base)
            for route, init, model, path, recover in (("base", "A", lp, base, lambda r:r),
                    ("SC1", "D", lp, base, lambda r:r), ("R3", "A", prepared.lp, trans, prepared.recover),
                    ("R3_SC1", "D", prepared.lp, trans, prepared.recover)):
                collector.run(case, "composition", seed, "train" if seed==2081 else "holdout", "block_inventory",
                              lp, sha, route, model, path, recover, ref, initializer=init)
            print(case, "composition captured", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    ap.add_argument("--coupled-probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    ap.add_argument("--v1", type=lambda x: Path(x).resolve(strict=True), required=True)
    ap.add_argument("--large", type=lambda x: Path(x).resolve(strict=True), required=True)
    ap.add_argument("--b3", type=lambda x: Path(x).resolve(strict=True))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--campaign", choices=("mechanism", "main", "geometry", "composition", "weight"), required=True)
    a = ap.parse_args()
    {"mechanism": mechanism, "main": main_campaign, "geometry": geometry_campaign,
     "composition": composition_campaign,"weight":weight_campaign}[a.campaign](a, Collector(a))
