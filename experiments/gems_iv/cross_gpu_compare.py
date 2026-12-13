"""Verify matched OpenCL inputs and quantify layout/Scan ratios on both GPUs."""

import argparse
import csv
import json
import math
from pathlib import Path


KEYS = ("workload", "case", "direction", "variant")
MATCH = ("rows", "cols", "nnz", "matrix_sha256", "launches", "samples")


def read_results(path):
    environment = json.loads((path / "environment.json").read_text())
    verification = json.loads((path / "verification.json").read_text())
    with (path / "summary.csv").open(newline="") as f:
        rows = {tuple(row[name] for name in KEYS): row for row in csv.DictReader(f)}
    return environment, verification, rows


def ratios(rows):
    def event(key):
        return float(rows[key]["gpu_median_us"])

    measurements = dict(b3={}, r3={}, sc1={})
    for workload, case, direction, variant in rows:
        if workload == "B3" and variant == "whole_csr_rows":
            time = event((workload, case, direction, variant))
            measurements["b3"][f"{case}/{direction}"] = dict(
                whole_csr_us=time, whole_over_fused=time / event((workload, case, direction, "fused_local_coupling")),
                whole_over_split=time / event((workload, case, direction, "split_csr_merge")),
            )
        if workload == "R3" and variant == "implicit_parallel_scan":
            scan = event((workload, case, direction, variant))
            csr_group = event((workload, case, direction, "explicit_prefix_csr_group"))
            measurements["r3"][f"{case}/{direction}"] = dict(
                group_csr_us=csr_group, parallel_scan_us=scan, group_csr_over_scan=csr_group / scan,
            )
        if workload == "SC1" and variant == "gpu_pc_scaling":
            measurements["sc1"][case] = dict(
                scaling_us=event((workload, case, direction, variant)),
                power_increment_us=event((workload, case, direction, "additional_fixed_power_iteration")),
            )
    return measurements


def compare(first, second, output):
    ea, va, a = read_results(first)
    eb, vb, b = read_results(second)
    if ea["device"] == eb["device"] or not a or a.keys() != b.keys():
        raise ValueError("The comparison requires different GPUs and identical operator settings")
    for item in ("kernel_sha256", "workgroup_size", "repeats", "warmups"):
        if ea[item] != eb[item]:
            raise ValueError(f"OpenCL benchmark configuration differs on {item}")
    if va["b3"] != vb["b3"] or va["r3"] != vb["r3"]:
        raise ValueError("B3 or R3 input fingerprints differ")
    for left, right in zip(va["sc1"], vb["sc1"], strict=True):
        for key in ("case", "matrix_sha256", "certificate", "power_steps", "clamped_rows", "clamped_cols"):
            if left[key] != right[key]:
                raise ValueError(f"SC1 matched case differs on {key}")
        for key in ("sigma_verification", "power_estimate"):
            if not math.isclose(left[key], right[key], rel_tol=1e-11, abs_tol=1e-11):
                raise ValueError(f"SC1 numeric result differs on {key}")

    paired = []
    for key, left in a.items():
        right = b[key]
        if any(left[field] != right[field] for field in MATCH):
            raise ValueError(f"Matched input or measurement configuration differs for {key}")
        first_us, second_us = float(left["gpu_median_us"]), float(right["gpu_median_us"])
        paired.append(dict(**dict(zip(KEYS, key)), **{field: left[field] for field in MATCH},
                           first_device=ea["device"], second_device=eb["device"], first_gpu_us=first_us,
                           second_gpu_us=second_us, second_over_first=second_us / first_us,
                           first_max_error=left["max_abs_error"], second_max_error=right["max_abs_error"]))
    output.mkdir(parents=True)
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    report = dict(settings=len(paired), kernel_sha256=ea["kernel_sha256"],
                  devices={ea["device"]: ratios(a), eb["device"]: ratios(b)})
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(paired)} paired settings verified on {ea['device']} and {eb['device']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=Path)
    parser.add_argument("--second", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare(args.first, args.second, args.output)
