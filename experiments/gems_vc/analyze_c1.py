"""Check the NA1 geometry and compare restart feedback to original-model merit."""

import argparse
import csv
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from run_c1 import INTERVAL, analyze, load_checkpoints, read_mps, read_rows, reform, save


def geometry(root):
    original, reduced = (read_mps(root / f"{name}.mps") for name in ("original", "NA1"))
    structure = analyze(original, "NA1", 5)
    group, kept = structure.column_group, structure.keep
    sizes = np.bincount(group)
    n = original.a.shape[1]
    eye = np.eye(reduced.a.shape[1])
    embedding = eye[group]
    ties = original.a[~kept]
    average = embedding.T / sizes[:, None]
    p = embedding @ average
    _, col, row, bs, os = load_checkpoints(root / "original-A1-B1/trace.bin")
    other, col_reduced, row_reduced, bs_reduced, os_reduced = load_checkpoints(root / "NA1-A1-B1/trace.bin")
    scaled_embedding = (bs * col)[:, None] * embedding / (bs_reduced * col_reduced)[None, :]
    gram_diag = np.sum(scaled_embedding ** 2, axis=0)
    pulled_back = np.sum(((bs * col)[:, None] * embedding) ** 2, axis=0)
    exact, restore, _ = reform(original, "NA1", structure)
    adjoint = exact.a.T.tocsr()
    rng = np.random.default_rng(7933)
    v = rng.normal(size=(256, n)) * 2 + 1
    target = v @ average.T
    projected_intersection = np.clip(target, exact.lo, exact.hi) @ embedding.T
    sequential = np.clip(v, original.lo, original.hi) @ p
    weighted_mean = (v * (bs * col)**2) @ embedding / pulled_back
    weighted_projection = np.clip(weighted_mean, exact.lo, exact.hi) @ embedding.T
    local_scaled_price_ratio = os * row[kept] / (os_reduced * row_reduced)
    pv = np.clip(rng.normal(size=(256, exact.a.shape[1])), exact.lo, exact.hi)
    local_action = (original.a @ (pv @ embedding.T).T).T[:, kept]
    differences = []
    for entry in other:
        x, y = entry["x"] / col_reduced / bs_reduced, entry["y"] / row_reduced / os_reduced
        rc = exact.cost - adjoint @ y
        recovered = restore(dict(primal=x, dual=y, reduced_cost=rc))
        target_rc = original.cost - original.a.T @ recovered["dual"]
        differences.append(dict(kkt=max(abs(target_rc - recovered["reduced_cost"])),
                                rc_map=max(abs(embedding.T @ target_rc - rc)),
                                dual_keep=max(abs(recovered["dual"][kept] - y)),
                                ties=max(abs(ties @ recovered["primal"]))))
    out = dict(original_shape=original.a.shape, reduced_shape=reduced.a.shape, rank_ties=int(np.linalg.matrix_rank(ties.toarray())),
               tied_rows=ties.shape[0], group_size_histogram=dict(sorted(Counter(map(int, sizes)).items())),
               embedding_norm_min=float(np.sqrt(sizes.min())), embedding_norm_max=float(np.sqrt(sizes.max())),
               scaled_pullback_diag_min=float(gram_diag.min()), scaled_pullback_diag_max=float(gram_diag.max()),
               scaled_pullback_condition=float(gram_diag.max() / gram_diag.min()),
               scaled_local_dual_factor_min=float(local_scaled_price_ratio.min()),
               scaled_local_dual_factor_max=float(local_scaled_price_ratio.max()),
               exact_tie_error=float(np.max(abs(ties @ embedding))),
               left_inverse_error=float(np.max(abs(average @ embedding - eye))),
               projection_idempotence_error=float(np.max(abs(p @ p - p))),
               projection_symmetry_error=float(np.max(abs(p - p.T))),
               projected_box_disagreement_max=float(np.max(abs(projected_intersection - sequential))),
               weighted_projection_difference_max=float(np.max(abs(projected_intersection - weighted_projection))),
               local_activity_error=float(np.max(abs(local_action - (reduced.a @ pv.T).T))),
               cost_map_error=float(np.max(abs(embedding.T @ original.cost - reduced.cost))),
               dual_map_checks=len(differences),
               **{f"max_{key}_error": float(max(d[key] for d in differences)) for key in differences[0]},
               original_scaling=dict(bound=float(bs), objective=float(os)),
               merged_scaling=dict(bound=float(bs_reduced), objective=float(os_reduced)))
    return out


def curves(folder):
    with gzip.open(folder / "iterates.csv.gz", "rt", newline="") as f:
        return list(csv.DictReader(f))


def feedback(root):
    summaries = read_rows(root / "summary.csv")
    event_dict = {}
    for row in read_rows(root / "restarts.csv"):
        event_dict[row["run_id"], int(row["iteration"])] = row
    audit, feedback_rows = [], []
    for summary in summaries:
        key = summary["run_id"]
        directory = root / key
        dense = curves(directory)
        checks = read_rows(directory / "checks.csv")
        check_by_iteration = {int(c["iteration"]): c for c in checks}
        for c in checks:
            k = int(c["iteration"])
            if c["restart_reason"] == "none":
                continue
            e = event_dict[key, k]
            stop = min(k + INTERVAL, len(dense))
            peak = max(float(r["original_merit"]) for r in dense[k:stop])
            # Native checks stop at the current projected point. The next window uses the restarted state.
            pre_merit = float(e["post_current_merit"])
            log_step = np.log(float(c["weight_after"])) - np.log(float(c["weight_before"]))
            native_log = np.log(float(c["raw_new_weight"])) - np.log(float(c["weight_before"]))
            pid = 0.99 * float(c["pid_error"]) + 0.01 * float(c["pid_integral"])
            if c["weight_branch"] == "pid" and abs(native_log - pid) > 1e-12:
                raise ValueError(f"PID telemetry mismatch at {key}/{k}")
            feedback_rows.append(dict(run_id=key, iteration=k, reason=c["restart_reason"], branch=c["weight_branch"],
                                      weight_before=c["weight_before"], weight_after=c["weight_after"],
                                      dc_over_dp=float(c["dual_distance"]) / max(float(c["primal_distance"]), 1e-300),
                                      log_weight_move=log_step, loop_peak_merit=peak, previous_proximal_merit=pre_merit,
                                      next_window_peak_fold=peak / max(pre_merit, 1e-300),
                                      next_proximal_fold=e["common_merit_jump_next"], next_window_check_merit=dense[stop - 1]["original_merit"],
                                      next_window_check_fixed_error=check_by_iteration[stop]["fixed_error"],
                                      current_fixed_error=c["fixed_error"], reference_fixed_error=c["reference_fixed_error"],
                                      relative_dual_primal=c["residual_ratio"], pre_current_merit=e["pre_current_merit"],
                                      anchor_merit=e["anchor_merit"], raw_new_weight=c["raw_new_weight"]))
        audit.append(dict(run_id=key, chronological_steps=len(dense), confirmed_checks=len(checks),
                          terminal_checks=sum(c["terminated"] == "1" for c in checks),
                          shared_merit_check_evaluations=sum(np.isfinite(float(c["merit"])) for c in checks),
                          pid=sum(c["weight_branch"] == "pid" for c in checks),
                          fallback=sum(c["weight_branch"] == "best_weight_fallback" for c in checks),
                          increase_over_ten=sum(c["run_id"] == key and float(c["next_proximal_fold"]) > 10 for c in feedback_rows)))
    return feedback_rows, audit


def cross_audit(root, rows):
    index = {row["run_id"]: row for row in rows}
    for route in ("original", "NA1"):
        for policy, options in (("B1", ("A2", "A4", "A5")), ("B2", ("A1", "A2", "A3"))):
            identifiers = [f"{route}-{a}-{policy}" for a in options]
            baseline, *_ = load_checkpoints(root / identifiers[0] / "trace.bin")
            for label in identifiers[1:]:
                compared, *_ = load_checkpoints(root / label / "trace.bin")
                if any(not np.array_equal(baseline[key], compared[key]) for key in ("iteration", "inner", "x", "y")):
                    raise ValueError(f"Non-equivalent zero-update trajectory: {label}")
            if any(index[key]["initial_weight"] != "1.0" for key in identifiers):
                raise ValueError(f"Unexpected initial weight in the alias experiment: {route}")
    return True


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"A1-B1": "Native weight + native restart", "A2-B1": "Fixed 1 + native restart",
              "A3-B1": "Clipped weight + native restart", "A1-B2": "No restart",
              "A1-B3": "Fixed 1,000-step restart", "A1-B4": "Original-merit restart"}
    palette = ("#bd482b", "#006b91", "#7462a5", "#333f50", "#ac722d", "#157256")
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6), layout="constrained", sharex="col")
    for j, route in enumerate(("original", "NA1")):
        for (key, name), color in zip(labels.items(), palette):
            data = curves(root / f"{route}-{key}")
            steps = [int(r["iteration"]) for r in data]
            values = [max(float(r["original_merit"]), 1e-16) for r in data]
            axes[0, j].semilogy(steps, values, label=name, color=color, linestyle="-", lw=.9, alpha=.87)
            axes[0, j].scatter(steps[-1], values[-1], s=8, color=color)
            axes[1, j].step(steps[::10], np.log10([float(r["weight"]) for r in data[::10]]), where="post",
                            color=color, lw=1.35, alpha=.92)
        axes[0, j].axhline(1e-6, color="#8c949c", linestyle=":", lw=1)
        axes[0, j].set_title("Original model" if j == 0 else "NA1 mapped to original model", loc="left", fontweight="bold")
        axes[1, j].set_xlim(0, 7000 if j == 0 else 14000)
        axes[1, j].set_xlabel("Iteration")
    for ax in axes.flat:
        ax.grid(alpha=.16)
    axes[0, 0].set_ylabel("Common original-model merit")
    axes[1, 0].set_ylabel("log10(primal weight)")
    axes[0, 0].legend(loc="upper right", fontsize=8, framealpha=.87)
    fig.suptitle("NA1 7933 | weight and restart interventions on V100", fontsize=15)
    fig.savefig(root / "weight_restart.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        cross_audit(args.root, read_rows(args.root / "summary.csv"))
        (args.root / "geometry.json").write_text(json.dumps(geometry(args.root), indent=2) + "\n")
        data, audit = feedback(args.root)
        save(args.root / "feedback.csv", data)
        save(args.root / "audits.csv", audit)
    if not args.no_plot:
        plot(args.root)
