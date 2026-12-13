"""Factor termination and native restart cadence in 20-step CUDA windows."""

import argparse
from pathlib import Path
import subprocess

import numpy as np

from run_c1 import (analyze, audit_run, load_checkpoints, probe, read_mps, reference,
                    reform, save)


def compare(trace_a, trace_b, stride=1):
    a, *_ = load_checkpoints(trace_a)
    b, *_ = load_checkpoints(trace_b)
    matched = b[::stride]
    length = min(len(a), len(matched))
    return dict(
        same_stop=int(a[-1]["iteration"]) == int(b[-1]["iteration"]),
        bitwise_common_prefix=all(np.array_equal(a[key][:length], matched[key][:length])
                                  for key in ("iteration", "x", "y")),
        max_x_difference=np.max(abs(a["x"][:length] - matched["x"][:length])),
        max_y_difference=np.max(abs(a["y"][:length] - matched["y"][:length])),
    )


def main(args):
    args.output.mkdir(parents=True)
    base = read_mps(args.main / "original.mps")
    merged, recover, _ = reform(base, "NA1", analyze(base, "NA1", 5))
    ref = reference(base, "scenario")
    routes = {"original": (base, lambda r: r), "NA1": (merged, recover)}
    rows = []
    for termination in (200, 20):
        for restart in (200, 20):
            for route, (model, restore) in routes.items():
                folder = args.output / f"{route}-terminal{termination}-restart{restart}"
                folder.mkdir()
                mps = args.main / f"{route}.mps"
                settings = dict(GEMS_VC_STOP_EVAL=str(termination), GEMS_VC_RESTART_EVAL=str(restart))
                capture = dict(GEMS_VB_TRACE=str(folder / "trace.bin"), GEMS_VB_DENSE=str(folder / "dense.bin"),
                               GEMS_VC_CHECKS=str(folder / "checks.csv"), GEMS_VC_RESTART_STATES=str(folder / "restart_states.bin"))
                _, [out], _ = probe(args.probe, mps, folder, {**settings, **capture}, "dense", interval=20)
                info, events = audit_run(folder, base, model, restore, ref, out, interval=20)
                main = args.main / f"{route}-A1-B1/trace.bin"
                comparison = {}
                if termination == restart == 200:
                    comparison.update({f"compared_with_200_window_{key}": value
                                       for key, value in compare(main, folder / "trace.bin", 10).items()})
                if termination == restart == 20 and args.reference:
                    old_trace = args.reference / f"{('base' if route == 'original' else 'NA1')}-default-C-e20/trace.bin"
                    comparison.update({f"compared_with_vb_20_{key}": value
                                       for key, value in compare(old_trace, folder / "trace.bin").items()})
                if termination == 20:
                    later_stop = args.output / f"{route}-terminal200-restart{restart}/trace.bin"
                    match = compare(later_stop, folder / "trace.bin")
                    if not match["bitwise_common_prefix"]:
                        raise ValueError(f"Independent termination gate changed the prefix: {route}, restart cadence {restart}")
                    comparison["termination_only_common_prefix_bitwise"] = True
                if events:
                    save(folder / "restart_metrics.csv", events)
                rows.append(dict(route=route, device_window=20, termination_interval=termination, restart_interval=restart,
                                 n_stop=out["iterations"], terminal_status=out["termination"], **comparison, **info))
                print(folder.name, out["iterations"], info["first_1e-6"], info["stable_1e-6"], info["restarts"], flush=True)
                save(args.output / "cadence_summary.csv", rows)
                subprocess.run(["zstd", "-T1", "-q", "--rm", str(folder / "dense.bin")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "main", "output", "reference"):
        parser.add_argument("--" + key, type=lambda p: Path(p).resolve(), required=(key != "reference"))
    main(parser.parse_args())
