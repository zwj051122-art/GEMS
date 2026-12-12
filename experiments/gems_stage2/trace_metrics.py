"""Summarize exported Nsight Systems CUDA activity without mixing clocks."""

import argparse
import csv
from pathlib import Path
import sqlite3


def activity(database, table, fields):
    exists = database.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone()
    return database.execute(f"SELECT {fields} FROM {table} ORDER BY start").fetchall() if exists else []


def active_interval_ns(rows):
    end = -1
    elapsed = 0
    for start, stop in rows:
        elapsed += max(0, stop - max(start, end))
        end = max(end, stop)
    return elapsed


def read_trace(path):
    with sqlite3.connect(path) as database:
        kernels = activity(database, "CUPTI_ACTIVITY_KIND_KERNEL", "start, end")
        copies = activity(database, "CUPTI_ACTIVITY_KIND_MEMCPY", "start, end, copyKind, bytes")
    if not kernels:
        raise ValueError(f"No recorded GPU kernels in {path}")
    start, end = min(x[0] for x in kernels), max(x[1] for x in kernels)
    gpu_active_ns = active_interval_ns(kernels)
    row = dict(trace=path.stem, kernels=len(kernels), kernel_sum_ms=sum(b-a for a, b in kernels)/1e6,
               kernel_active_ms=gpu_active_ns/1e6, kernel_span_ms=(end-start)/1e6,
               kernel_active_fraction=gpu_active_ns / (end - start))
    for kind, name in ((1, "host_to_device"), (2, "device_to_host"), (8, "device_to_device")):
        selected = [(a, b, size) for a, b, tag, size in copies if tag == kind]
        row[f"{name}_count"] = len(selected)
        row[f"{name}_total_bytes"] = sum(size for _, _, size in selected)
        row[f"{name}_copy_sum_ms"] = sum(b-a for a, b, _ in selected)/1e6
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [read_trace(path) for path in args.traces]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
