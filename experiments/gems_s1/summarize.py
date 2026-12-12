"""Collect per-case S1 spectra and per-mode timing summaries."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def load(directory):
    with (directory / "timings.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(folders, output):
    output.mkdir(parents=True, exist_ok=True)
    spectra = []
    runs = []
    for folder in folders:
        spectra.extend(json.loads(path.read_text()) for path in sorted(folder.glob("*/spectrum.json")))
        runs.extend(load(folder))
    keys = ("config", "periods", "formulation", "mode", "run")
    groups = defaultdict(list)
    for record in runs:
        groups[tuple(record[k] for k in keys)].append(record)
    times = []
    for dimensions, group in groups.items():
        row = dict(zip(keys, dimensions))
        row["runs"] = len(group)
        row["accepted"] = sum(g["passes"] == "True" for g in group)
        row["statuses"] = "|".join(sorted({g["status"] for g in group}))
        row["step_reasons"] = "|".join(sorted({g["step_reason"] for g in group}))
        for column in ("end_to_end_ms", "api_wall_ms", "step_ms", "pc_guard_ms", "pi_iterations",
                       "eta", "solver_iterations"):
            values = [float(g[column]) for g in group if g[column]]
            if values:
                row[column + "_median"] = median(values)
                row[column + "_min"] = min(values)
                row[column + "_max"] = max(values)
        for column in ("max_primal_violation", "dual_stationarity", "relative_objective_error",
                       "relative_certificate_gap", "solver_dual"):
            values = [float(g[column]) for g in group if g[column] and g["passes"] == "True"]
            if values:
                row[column + "_max_accepted"] = max(values)
        times.append(row)
    write(output / "spectra.csv", spectra)
    write(output / "runs.csv", runs)
    write(output / "timing_summary.csv", times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.folders, args.output)
