"""Run the SC1 detector on an LP and audit the actual scaled matrix."""

import argparse
import json
from pathlib import Path
import sys

from sc1 import certificate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_s1"))
from check_spectrum import read_csr
from run_s1 import call


def run(args):
    directory = args.output.resolve()
    directory.mkdir(parents=True)
    setup, results, steps, _ = call(args.probe, args.model, args.profile, "C", 0, 1,
                                    args.limit, directory / "probe", dump=directory)
    if not (directory / "norm_input.csr").exists():
        record = dict(rule_id="GEMS-SC1", certificate="not_evaluated", reasons=["presolve_finished"])
    else:
        before, actual = (read_csr(directory / f"{name}.csr") for name in ("before_pc", "norm_input"))
        record = dict(rule_id="GEMS-SC1", **certificate(before, actual, setup["pc"], setup["alpha"]),
                      native_route=steps[0][1] if steps[0] else None,
                      solver_status=results[0]["termination"])
    (directory / "certificate.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--model", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("isolated", "default", "no_pc"), default="isolated")
    parser.add_argument("--limit", type=float, default=20)
    run(parser.parse_args())
