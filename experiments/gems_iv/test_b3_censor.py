import unittest

from b3_censor import MODES, agreement, evaluate, outcome


def fixture(name, split, seed):
    return dict(case=name, split=split, subgroup="new_seed_and_ratio", seed=seed, rho=.1,
                blocks=16, block_vars=64, max_coupling_row_nnz=25, effective_coupling_rows=30,
                active_coupling_rows=32, avg_blocks_per_row=4, avg_span_fraction=.2,
                median_column_gap=3)


def solve(case, mode, event, ms, status=None):
    return dict(case=case, mode=mode, passes=event, api_wall_ms=ms,
                status=(1 if event else 5) if status is None else status)


class FixedHorizonTest(unittest.TestCase):
    def test_distinguishes_known_late_completion_from_time_limit_and_failure(self):
        self.assertEqual(outcome(solve("p", "csr", True, 370), 600), (370, True, "event"))
        self.assertEqual(outcome(solve("p", "csr", True, 640), 600), (600, False, "past_horizon"))
        self.assertEqual(outcome(solve("p", "csr", False, 610), 600), (600, False, "time_limit"))
        self.assertEqual(outcome(solve("p", "csr", False, 30, status=1), 600),
                         (600, False, "terminal_failure"))

    def test_pairwise_comparison_leaves_unresolved_censor_ties_unranked(self):
        observed = {mode: (600, False, "time_limit") for mode in MODES}
        observed["fused"] = (200, True, "event")
        predicted = {mode: 600 for mode in MODES} | {"fused": 200}
        self.assertEqual(agreement(observed, predicted), (3, 3.))

    def test_all_censored_holdout_has_no_oracle_but_counts_in_policy_score(self):
        structures = [fixture("train", "train", 241), fixture("holdout", "holdout", 997)]
        solves = [solve("train", mode, mode == "fused", 30 if mode == "fused" else 610) for mode in MODES]
        solves += [solve("holdout", mode, False, 610) for mode in MODES]
        observations, decisions, predictions, summary = evaluate(structures, solves, 600)
        self.assertEqual(len(observations), 8)
        self.assertEqual(len(predictions), 12)
        self.assertEqual(summary["heldout_with_verified_layout"], 0)
        self.assertEqual(summary["outcome_counts"]["time_limit"], 7)
        for row in decisions:
            self.assertEqual(row["selected"], "fused")
            self.assertIsNone(row["best_by_horizon"])
            self.assertEqual(row["selected_restricted_ms"], 600)
            self.assertEqual(row["comparable_pairs"], 0)

    def test_short_measured_censor_limits_the_common_horizon(self):
        structures = [fixture("train", "train", 241), fixture("holdout", "holdout", 997)]
        solves = [solve(case, mode, mode != "csr", 500) for case in ("train", "holdout") for mode in MODES]
        _, decisions, _, summary = evaluate(structures, solves, 600)
        self.assertEqual(summary["horizon_ms"], 500)
        self.assertEqual(summary["heldout_with_verified_layout"], 1)
        self.assertTrue(all(r["best_by_horizon"] == "split" for r in decisions))


if __name__ == "__main__":
    unittest.main()
