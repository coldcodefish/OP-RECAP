"""Leakage and scientific semantics checks for grouped information analysis."""
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oprecap.prediction import compare_information


class PredictionTests(unittest.TestCase):
    def setUp(self):
        index = pd.Index([f"s{i:02d}" for i in range(16)])
        a = np.array([1., 3., 5., 7., 2., 4., 6., 8., 1., 4., 5., 8., 2., 3., 6., 7.])
        self.p = pd.DataFrame({"A": a, "B": 10 - a}, index=index)
        self.y = pd.DataFrame({"endpoint": 2 * a + 0.5}, index=index)
        self.groups = pd.Series(np.repeat(["g0", "g1", "g2", "g3"], 4), index=index)
        self.options = dict(feature_transform="none", alphas=(0.1,), budget=3, bootstrap_repeats=0)

    def test_every_outer_group_is_excluded_from_training(self):
        result = compare_information(self.p, self.y, self.groups, **self.options)
        self.assertEqual(len(result["folds"]), len(self.p))
        self.assertEqual(result["folds"].sample_id.nunique(), len(self.p))
        for row in result["tuning"].itertuples():
            train_groups = json.loads(row.train_groups)
            self.assertNotIn(row.held_out_group, train_groups)
            self.assertEqual(len(train_groups), 3)
            self.assertEqual((row.n_train, row.n_test), (12, 4))

    def test_held_out_response_cannot_affect_its_own_predictions(self):
        before = compare_information(self.p, self.y, self.groups, **self.options)
        changed = self.y.copy()
        changed.loc[self.groups == "g1", "endpoint"] += 5000
        after = compare_information(self.p, changed, self.groups, **self.options)
        columns = ["sample_id", "model", "predicted_model_scale"]
        a = before["predictions"].query("group == 'g1'")[columns].reset_index(drop=True)
        b = after["predictions"].query("group == 'g1'")[columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
        a_tune = before["tuning"].query("held_out_group == 'g1'").reset_index(drop=True)
        b_tune = after["tuning"].query("held_out_group == 'g1'").reset_index(drop=True)
        pd.testing.assert_frame_equal(a_tune, b_tune)

    def test_equal_total_p_can_retain_distinct_molecular_information(self):
        result = compare_information(self.p, self.y, self.groups, **self.options)
        metrics = result["metrics"].set_index("model")
        baseline = metrics.loc["background", "mae"]
        total = metrics.loc["background_plus_total_p", "mae"]
        molecules = metrics.loc["background_plus_molecules", "mae"]
        self.assertAlmostEqual(baseline, total, places=12)
        self.assertLess(molecules, baseline * 0.05)
        self.assertEqual(result["settings"]["compound_columns"], ["A", "B"])

    def test_scaling_uses_training_samples_only(self):
        p = self.p.copy()
        p.loc[self.groups == "g3", "A"] = [1000., 1001., 1002., 1003.]
        p["B"] = 2.
        result = compare_information(p, self.y, self.groups, **self.options)
        train = self.groups != "g3"
        test = ~train
        # Independent explicit fit for the same prescribed alpha. Held-out
        # extreme concentrations must not influence scaler mean or variance.
        x = np.column_stack([np.ones(len(p)), p.to_numpy()])
        manual = make_pipeline(StandardScaler(), Ridge(alpha=0.1))
        manual.fit(x[train], self.y.loc[train, "endpoint"])
        expected = manual.predict(x[test])
        actual = result["predictions"].query(
            "group == 'g3' and model == 'background_plus_molecules'"
        ).sort_values("sample_id")["predicted_model_scale"].to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)

    def test_invalid_alignment_missingness_and_flags_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly the same sample IDs"):
            compare_information(self.p, self.y.iloc[:-1], self.groups, **self.options)
        bad = self.p.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or nonfinite"):
            compare_information(bad, self.y, self.groups, **self.options)
        bad.iloc[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            compare_information(bad, self.y, self.groups, **self.options)
        flags = pd.DataFrame(1., index=self.p.index, columns=self.p.columns)
        flags.iloc[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "0 or 1"):
            compare_information(self.p, self.y, self.groups, detections=flags, **self.options)
        wrong_groups = self.groups.copy()
        wrong_groups.loc[wrong_groups == "g2"] = "g1"
        wrong_groups.loc[wrong_groups == "g3"] = "g1"
        with self.assertRaisesRegex(ValueError, "three groups"):
            compare_information(self.p, self.y, wrong_groups, **self.options)

    def test_threshold_uses_original_response_units_and_absence_is_explicit(self):
        result = compare_information(
            self.p, self.y, self.groups, response_transform="log1p",
            positive_threshold=9.5, **self.options
        )
        expected_positive_count = int(self.y.endpoint.ge(9.5).sum())
        self.assertTrue(result["metrics"].positive_count.eq(expected_positive_count).all())
        for row in result["selections"].itertuples():
            self.assertEqual(row.is_positive, row.observed_raw >= 9.5)
        unlabeled_cutoff = compare_information(self.p, self.y, self.groups, **self.options)
        self.assertTrue(unlabeled_cutoff["metrics"].hits.isna().all())
        self.assertTrue(unlabeled_cutoff["selections"].is_positive.isna().all())


if __name__ == "__main__":
    unittest.main()
