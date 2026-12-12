"""Check largest explicit case at a common longer limit for A and D."""

import argparse
import csv
from pathlib import Path

from run_s1 import (FIELDS, original_metrics, production_instance, rows_for,
                    solve_highs)


def run(args):
    args.output.mkdir(parents=True)
    periods = 4096
    instance = production_instance(periods, 11)
    ref = solve_highs(args.existing / f"t{periods}-recurrence.mps")
    optimum = original_metrics(instance, "recurrence", ref)["objective"]
    if ref.status != "Optimal" or optimum is None:
        raise RuntimeError("No reference for the large case")
    record = dict(path=args.existing / f"t{periods}-explicit.mps", instance=instance, optimum=optimum)
    key = dict(config="isolated_extended_limit", periods=periods, formulation="explicit")
    with (args.output / "timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for mode in ("A", "D"):
            rows = list(rows_for(args, record, key, "isolated", mode, "cold", 0, 1,
                                 None, args.output, 0))
            writer.writerows(rows)
            stream.flush()
            print(mode, rows[0]["status"], rows[0]["passes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--existing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=90)
    run(parser.parse_args())
