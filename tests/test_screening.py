"""Scientific invariants for panel screening, using standard-library unittest."""
import json
import unittest

import numpy as np
import pandas as pd

from oprecap.screening import enumerate_panels, evaluate_panels, rank_samples, select_panel


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.p = pd.DataFrame({
            "A": [9., 8., 1., 1., 7., 6., 1., 1.],
            "B": [1., 1., 7., 8., 1., 1., 6., 7.],
            "C": [2., 2., 2., 2., 2., 2., 2., 2.],
        }, index=[f"s{i}" for i in range(8)])
        self.y = pd.Series([10., 9., 0., 1., 8., 7., 0., 1.], index=self.p.index)
        self.regions = pd.Series(["r1"] * 4 + ["r2"] * 4, index=self.p.index)

    def test_mean_ratio_is_not_pooled_ratio(self):
        p = pd.DataFrame({"A": [9., 1.], "B": [1., 1.]}, index=["x", "y"])
        result = enumerate_panels(p, pd.Series([1., 0.], index=p.index), panel_size=1, budget=1)
        a = result.iloc[0]
        self.assertAlmostEqual(a.mean_phosphorus_coverage, 0.7)
        self.assertAlmostEqual(a.pooled_phosphorus_coverage, 10 / 12)
        self.assertEqual(a.hits, 1)

    def test_all_715_panels(self):
        p = pd.DataFrame(np.ones((3, 13)), columns=[f"c{i:02d}" for i in range(13)], index=["a", "b", "c"])
        result = enumerate_panels(p, pd.Series([1., 2., 3.], index=p.index), panel_size=4, budget=1)
        self.assertEqual(len(result), 715)
        self.assertTrue(np.allclose(result.mean_phosphorus_coverage, 4 / 13))

    def test_threshold_ties_are_inclusive(self):
        y = pd.Series([2., 2., 1., 1., 0., 0., 0., 0.], index=self.p.index)
        table = enumerate_panels(self.p, y, panel_size=1, budget=1, high_response_fraction=0.125)
        self.assertEqual(table.n_high_response.unique().tolist(), [2])

    def test_frozen_panel_ranks_unlabeled_new_samples(self):
        model = select_panel(self.p, self.y, panel_size=1, budget=2)
        self.assertEqual(model["compounds"], ["A"])
        future = pd.DataFrame({"A": [0., 2., 9.]}, index=["new3", "new1", "new2"])
        ranked = rank_samples(future, model, budget=1)
        self.assertEqual(ranked.loc[ranked.selected, "sample_id"].tolist(), ["new2"])
        self.assertEqual(ranked.loc[ranked.zero_score, "sample_id"].tolist(), ["new3"])

    def test_id_sorting_controls_score_ties(self):
        p = pd.DataFrame({"A": [1., 1., 1.]}, index=["z", "b", "a"])
        result = rank_samples(p, ["A"], budget=1)
        self.assertEqual(result.sample_id.tolist(), ["a", "b", "z"])
        self.assertTrue(result.tied_at_cutoff.all())

    def test_stratified_split_no_overlap_and_budget(self):
        output = evaluate_panels(self.p, self.y, self.regions, panel_size=1, repeats=5, train_fraction=0.5, selection_fraction=0.25)
        self.assertEqual(len(output["splits"]), 5)
        self.assertTrue((output["detail"].test_budget == 1).all())
        for row in output["splits"].itertuples():
            train, test = set(json.loads(row.training_sample_ids_json)), set(json.loads(row.test_sample_ids_json))
            self.assertFalse(train & test)
            self.assertEqual(train | test, set(self.p.index))
            self.assertEqual(row.threshold, self.y.loc[list(train)].max())

    def test_test_responses_do_not_change_selection(self):
        options = dict(panel_size=1, repeats=1, train_fraction=0.5, selection_fraction=0.25, seed=9)
        a = evaluate_panels(self.p, self.y, self.regions, **options)
        test_ids = json.loads(a["splits"].iloc[0].test_sample_ids_json)
        changed = self.y.copy()
        changed.loc[test_ids] = np.arange(len(test_ids)) + 1000
        b = evaluate_panels(self.p, changed, self.regions, **options)
        cols = ["strategy", "panel_id", "compounds_json", "threshold", "selected_sample_ids_json"]
        pd.testing.assert_frame_equal(a["detail"][cols], b["detail"][cols])
        self.assertNotEqual(a["detail"].test_high_response_count.iloc[0], b["detail"].test_high_response_count.iloc[0])

    def test_reproducible_and_input_order_invariant(self):
        kwargs = dict(panel_size=1, repeats=4, train_fraction=0.5)
        a = evaluate_panels(self.p, self.y, self.regions, **kwargs)
        b = evaluate_panels(self.p.iloc[::-1, ::-1], self.y.iloc[::-1], self.regions.iloc[::-1], **kwargs)
        pd.testing.assert_frame_equal(a["detail"], b["detail"])

    def test_region_quota_expectation_is_posthoc(self):
        result = evaluate_panels(self.p, self.y, self.regions, panel_size=1, repeats=1, train_fraction=0.5, selection_fraction=0.5)
        split = result["splits"].iloc[0]
        test_ids = json.loads(split.test_sample_ids_json)
        high = self.y.loc[test_ids] >= split.threshold
        for row in result["detail"].itertuples():
            selected = json.loads(row.selected_sample_ids_json)
            expected = 0.
            for region in self.regions.unique():
                region_test = self.regions.loc[test_ids].eq(region)
                k = int(self.regions.loc[selected].eq(region).sum())
                expected += k * float(high[region_test].mean())
            self.assertAlmostEqual(row.quota_expected_hits, expected)

    def test_leave_region_out_prior_is_not_invented(self):
        result = evaluate_panels(self.p, self.y, self.regions, panel_size=1, mode="leave_one_region_out")
        self.assertEqual(len(result["splits"]), 2)
        self.assertNotIn("region_prior", result["detail"].strategy.tolist())
        for row in result["splits"].itertuples():
            test_ids = json.loads(row.test_sample_ids_json)
            self.assertEqual(self.regions.loc[test_ids].unique().tolist(), [row.held_out_region])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            evaluate_panels(self.p, self.y, self.regions, panel_size=1, mode="leave_one_region_out", include_region_prior=True)

    def test_invalid_inputs_are_explicit(self):
        bad = self.p.copy()
        bad.iloc[0] = 0
        with self.assertRaisesRegex(ValueError, "zero-total"):
            enumerate_panels(bad, self.y, panel_size=1, budget=1)
        with self.assertRaisesRegex(ValueError, "IDs do not match"):
            enumerate_panels(self.p, self.y.iloc[:-1], panel_size=1, budget=1)
        bad = self.p.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or nonfinite"):
            rank_samples(bad, ["A"], 1)
        with self.assertRaisesRegex(ValueError, "exceed max_panels"):
            enumerate_panels(self.p, self.y, panel_size=1, budget=1, max_panels=2)

    def test_absolute_budgets_match_fractional_run_and_remain_deterministic(self):
        options = dict(panel_size=1, repeats=4, train_fraction=0.5,
                       selection_fraction=0.5, seed=31)
        fractional = evaluate_panels(self.p, self.y, self.regions, **options)
        explicit = evaluate_panels(self.p, self.y, self.regions,
                                   train_budget=2, test_budget=2, **options)
        reordered = evaluate_panels(self.p.iloc[::-1, ::-1], self.y.iloc[::-1],
                                    self.regions.iloc[::-1], train_budget=2,
                                    test_budget=2, **options)
        for name in ("detail", "summary", "splits", "panel_frequencies", "contrasts"):
            pd.testing.assert_frame_equal(fractional[name], explicit[name])
            pd.testing.assert_frame_equal(explicit[name], reordered[name])
        self.assertEqual(explicit["settings"]["train_budget"], 2)
        self.assertEqual(explicit["settings"]["test_budget"], 2)
        self.assertEqual(explicit["settings"]["actual_train_budgets"], [2])
        self.assertEqual(explicit["settings"]["actual_test_budgets"], [2])

    def test_absolute_budgets_handle_unequal_region_sizes_and_partial_defaults(self):
        regions = pd.Series(["r1"] * 2 + ["r2"] * 3 + ["r3"] * 3,
                            index=self.p.index)
        options = dict(panel_size=1, mode="leave_one_region_out",
                       selection_fraction=0.5)
        absolute = evaluate_panels(self.p, self.y, regions,
                                   train_budget=3, test_budget=2, **options)
        self.assertEqual(absolute["splits"].n_test.tolist(), [2, 3, 3])
        self.assertEqual(absolute["splits"].test_budget.tolist(), [2, 2, 2])
        self.assertEqual(absolute["splits"].train_budget.tolist(), [3, 3, 3])
        fixed_train = evaluate_panels(self.p, self.y, regions,
                                      train_budget=2, **options)
        self.assertEqual(fixed_train["splits"].test_budget.tolist(), [1, 2, 2])
        self.assertEqual(fixed_train["splits"].train_budget.tolist(), [2, 2, 2])
        self.assertEqual(fixed_train["settings"]["actual_test_budgets"], [1, 2])
        fixed_test = evaluate_panels(self.p, self.y, regions,
                                     test_budget=1, **options)
        self.assertEqual(fixed_test["splits"].test_budget.tolist(), [1, 1, 1])
        self.assertEqual(fixed_test["splits"].train_budget.tolist(), [3, 3, 3])

    def test_absolute_budgets_preserve_training_only_threshold_and_selection(self):
        options = dict(panel_size=1, repeats=1, train_fraction=0.5,
                       train_budget=3, test_budget=2, seed=9)
        before = evaluate_panels(self.p, self.y, self.regions, **options)
        split = before["splits"].iloc[0]
        train_ids = json.loads(split.training_sample_ids_json)
        test_ids = json.loads(split.test_sample_ids_json)
        self.assertEqual(split.threshold, self.y.loc[train_ids].max())
        changed = self.y.copy()
        changed.loc[test_ids] = np.arange(len(test_ids)) + 1000
        after = evaluate_panels(self.p, changed, self.regions, **options)
        cols = ["strategy", "panel_id", "compounds_json", "threshold",
                "selected_sample_ids_json", "train_budget", "test_budget"]
        pd.testing.assert_frame_equal(before["detail"][cols], after["detail"][cols])

    def test_absolute_budget_errors_identify_the_subset_and_split(self):
        regions = pd.Series(["r1"] * 2 + ["r2"] * 3 + ["r3"] * 3,
                            index=self.p.index)
        options = dict(panel_size=1, mode="leave_one_region_out")
        with self.assertRaisesRegex(ValueError, "test_budget=3 exceeds the 2 test samples in split 1"):
            evaluate_panels(self.p, self.y, regions, test_budget=3, **options)
        with self.assertRaisesRegex(ValueError, "train_budget=6 exceeds the 5 training samples in split 2"):
            evaluate_panels(self.p, self.y, regions, train_budget=6, **options)
        for name in ("train_budget", "test_budget"):
            for value in (0, -1, True, 2.5):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name + " must be a positive integer"):
                        evaluate_panels(self.p, self.y, regions,
                                        **{name: value}, **options)


if __name__ == "__main__":
    unittest.main()
