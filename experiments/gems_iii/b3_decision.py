"""Detect crossing constraints and assess a calibrated, guarded layout policy."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy import sparse

from lp import read_mps


METHODS = ("csr", "split", "direct", "fused")
FUNCTIONS = ("rho", "log_max_row_nnz", "effective_row_fraction", "normalized_fanout",
             "avg_span_fraction", "log_column_gap")
MIN_IMPROVEMENT = 0.10


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def observed_decomposition(a, blocks):
    if blocks < 2 or a.shape[1] % blocks:
        raise ValueError("Expected equal, contiguous column blocks")
    width = a.shape[1] // blocks
    nonlocal_rows = []
    for row in np.flatnonzero(np.diff(a.indptr) > 0):
        support = a.indices[a.indptr[row]:a.indptr[row+1]] // width
        if support.min() != support.max():
            nonlocal_rows.append(int(row))
    return a[nonlocal_rows], nonlocal_rows


def features(c, blocks, block_vars):
    degrees = np.diff(c.indptr)
    active = degrees > 0
    fanout, spans, local_gaps = [], [], []
    for i in np.flatnonzero(active):
        indices = c.indices[c.indptr[i]:c.indptr[i+1]]
        linked = np.unique(indices // block_vars)
        fanout.append(len(linked))
        spans.append(int(linked[-1] - linked[0]))
        local_gaps.extend(np.diff(indices).tolist())
    cols = np.bincount(c.indices, minlength=c.shape[1])
    effective = float(c.nnz ** 2 / np.dot(degrees.astype(np.float64), degrees))
    return dict(
        active_coupling_rows=int(active.sum()), active_coupling_cols=int((cols > 0).sum()),
        effective_coupling_rows=effective, max_coupling_row_nnz=int(degrees.max()),
        p95_coupling_row_nnz=float(np.quantile(degrees[active], .95)),
        max_coupling_col_nnz=int(cols.max()), avg_blocks_per_row=float(np.mean(fanout)),
        max_blocks_per_row=int(max(fanout)), avg_span_fraction=float(np.mean(spans)/(blocks - 1)),
        max_span_fraction=float(max(spans)/(blocks - 1)),
        median_column_gap=float(np.median(local_gaps)),
    )


def identify(info, blocks):
    if info["active_coupling_rows"] <= 8:
        return "concentrated"
    if info["max_blocks_per_row"] == 2:
        return "chain" if info["max_span_fraction"] <= 1. / (blocks-1) else "dispersed"
    if info["effective_coupling_rows"] / info["active_coupling_rows"] < .8:
        return "irregular"
    return "global"


def vector(row):
    return np.asarray((float(row["rho"]), np.log1p(float(row["max_coupling_row_nnz"])),
                       float(row["effective_coupling_rows"]) / float(row["active_coupling_rows"]),
                       float(row["avg_blocks_per_row"]) / float(row["blocks"]),
                       float(row["avg_span_fraction"]), np.log1p(float(row["median_column_gap"]))))


def fit(items, performance):
    if not items:
        raise ValueError("No accepted full-CSR training samples to calibrate")
    x = np.stack([vector(row) for row in items])
    # Standardize using training data only. Regularize near-constant dimensions.
    scale = np.maximum(x.std(axis=0), 1e-12)
    return dict(device="Tesla V100 PCIe 32 GiB", rows=int(items[0]["rows"]),
                columns=8192, blocks=64, layout="contiguous",
                local_nnz=int(items[0]["nnz"]) - int(items[0]["coupling_nnz"]),
                rho_min=float(x[:, 0].min()), rho_max=float(x[:, 0].max()),
                inputs=FUNCTIONS, scale=scale.tolist(), predictions=[
                    dict(case=row["case"], topology=row["detected"], x=vector(row).tolist(),
                         times=performance[row["case"]])
                    for row in items])


def select(model, row, rho_only=False):
    if (int(row["blocks"]) != model["blocks"] or int(row["cols"]) != model["columns"]
            or int(row["rows"]) != model["rows"] or int(row["nnz"]) - int(row["coupling_nnz"]) != model["local_nnz"]
            or not model["rho_min"] <= float(row["rho"]) <= model["rho_max"]):
        return "csr", "outside_calibration"
    target = vector(row)
    scale = np.asarray(model["scale"])
    if not np.isfinite(target).all():
        return "csr", "invalid_features"
    if rho_only:
        target, scale = target[:1], scale[:1]
    ranked = []
    for sample in model["predictions"]:
        x = np.asarray(sample["x"])
        if rho_only:
            x = x[:1]
        penalty = 0 if rho_only or sample["topology"] == row["detected"] else 1.25
        distance = float(np.linalg.norm((x-target)/scale) + penalty)
        ranked.append((distance, sample))
    nearest = sorted(ranked, key=lambda pair: pair[0])[:3]
    estimates = {}
    for method in METHODS:
        ratios, weights = [], []
        for distance, case in nearest:
            times = case["times"]
            if method in times and "csr" in times:
                ratios.append(np.log(times[method] / times["csr"]))
                weights.append(1. / (0.10 + distance))
        if ratios:
            estimates[method] = float(np.exp(np.average(ratios, weights=weights)))
    winner = min(estimates, key=estimates.get)
    if estimates[winner] >= 1 - MIN_IMPROVEMENT:
        return "csr", "insufficient_predicted_improvement"
    return winner, "calibrated_candidate"


def inspect_case(args, expected):
    directory = args.data / expected["case"]
    c = sparse.load_npz(directory / "coupling.npz")
    if (directory / "original.mps").exists():
        a = read_mps(directory / "original.mps").a
    else:
        from block_structure import matrices

        blocks, width = int(expected["blocks"]), int(expected["block_vars"])
        local, _ = matrices(blocks, width, 0, int(expected["seed"]))
        a = sparse.vstack((local, c), format="csr")
    blocks = int(expected["blocks"])
    observed, locations = observed_decomposition(a, blocks)
    if observed.nnz != c.nnz or locations != (4096 + np.flatnonzero(np.diff(c.indptr))).tolist():
        raise ValueError(f"Crossing-row detector differs from generated structure for {directory}")
    # The topology classifier is evaluated against the independently detected rows.
    detail = features(observed, blocks, a.shape[1] // blocks)
    found = identify(detail, blocks)
    if found != expected["detected"]:
        raise RuntimeError(f"Topology label differs on independent reconstruction: {directory}")
    return dict(case=expected["case"], intended=expected["topology"], detected=found,
                crossing_rows=len(locations), crossing_nnz=observed.nnz,
                label_matches=found == expected["topology"])


def inspect_model(args):
    model = read_mps(args.input)
    a = model.a
    coupling, locations = observed_decomposition(a, args.blocks)
    info = dict(cols=a.shape[1], rows=a.shape[0], blocks=args.blocks,
                block_vars=a.shape[1] // args.blocks, nnz=a.nnz, coupling_nnz=coupling.nnz,
                rho=coupling.nnz / a.nnz if a.nnz else 0., crossing_rows=locations)
    candidate, reason = "csr", "no_crossing_rows"
    if locations:
        info.update(features(coupling, args.blocks, info["block_vars"]))
        info["detected"] = identify(info, args.blocks)
        reason = "no_calibration"
        if args.calibration:
            learned = json.loads(args.calibration.read_text())
            if args.hardware != learned["device"]:
                reason = "uncalibrated_hardware"
            else:
                candidate, reason = select(learned, info)
    else:
        info["detected"] = "uncoupled"
    args.output.mkdir(parents=True)
    report = dict(**info, candidate=candidate, reason=reason)
    (args.output / "decision.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def calibrate(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_stage2"))
    structure = rows(args.data / "structures.csv")
    audits = [inspect_case(args, row) for row in structure]
    grouped = defaultdict(list)
    for row in rows(args.data / "solves.csv"):
        if row["session"] == "warm":
            passed = row["passes"] == "True" and float(row["abs_dual_stationarity"]) <= 1e-4
            grouped[row["case"], row["mode"]].append(float(row["end_to_end_ms"]) if passed else None)
    performance = defaultdict(dict)
    for (case, method), times in grouped.items():
        if all(time is not None for time in times):
            performance[case][method] = median(times)
    items = [r for r in structure if r["split"] == "train" and "csr" in performance[r["case"]]]
    learned = fit(items, performance)
    args.output.mkdir(parents=True)
    (args.output / "calibration.json").write_text(json.dumps(learned, indent=2))
    results = []
    for row in structure:
        case = row["case"]
        if row["split"] != "holdout":
            continue
        times = performance[case]
        oracle = min(times, key=times.get) if times else None
        for type_name in ("topology", "rho_only"):
            candidate, reason = select(learned, row, rho_only=type_name == "rho_only")
            selected, best = times.get(candidate), times.get(oracle)
            results.append(dict(case=case, policy=type_name, selected=candidate, reason=reason,
                                best=oracle, selected_ms=selected, best_ms=best,
                                csr_ms=times.get("csr"), selected_valid=selected is not None,
                                slowdown_over_best=selected-best if selected is not None else None))
    for name, data in (("holdout.csv", results), ("recognition.csv", audits)):
        with (args.output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, list(data[0]))
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--hardware", help="Device label used for the calibration")
    args = parser.parse_args()
    if args.input:
        if args.blocks is None:
            parser.error("--input requires --blocks")
        inspect_model(args)
    else:
        calibrate(args)
