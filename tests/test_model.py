"""Numerical round-trip and input alignment checks for portable response models."""
import copy
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oprecap.model import fit_response_model, predict_response_model


class PortableModelTests(unittest.TestCase):
    def setUp(self):
        self.ids = pd.Index([f"W{i:02d}" for i in range(16)])
        a = np.arange(1, 17, dtype=float)
        self.p = pd.DataFrame({"A": a, "B": 3 + a % 4}, index=self.ids)
        self.bg = pd.DataFrame({"toc": a % 5}, index=self.ids)
        self.flags = self.p.gt(5).astype(int)
        self.y = pd.DataFrame({"ERE": 1.3 * a + 0.2, "ERa": 0.5 * a ** 2 + 1}, index=self.ids)
        self.groups = pd.Series(np.repeat(["g0", "g1", "g2", "g3"], 4), index=self.ids)

    def test_json_roundtrip_matches_sklearn_predictions(self):
        model = fit_response_model(self.p, self.y, self.groups, background=self.bg,
                                   feature_transform="none", alphas=(0.1,))
        frozen = json.loads(json.dumps(model, allow_nan=False))
        predicted = predict_response_model(self.p, frozen, background=self.bg, budget=3)
        x = np.column_stack([self.bg.to_numpy(), self.p.to_numpy()])
        for endpoint in self.y:
            expected = make_pipeline(StandardScaler(), Ridge(alpha=0.1)).fit(x, self.y[endpoint]).predict(x)
            actual = predicted.query("endpoint == @endpoint").set_index("sample_id").loc[self.ids]
            np.testing.assert_allclose(actual.predicted_response, expected, atol=1e-12, rtol=1e-12)
            self.assertEqual(int(actual.selected.sum()), 3)
        self.assertEqual(model["training_n_samples"], 16)

    def test_group_tuning_matches_explicit_pipeline(self):
        model = fit_response_model(self.p, self.y[["ERE"]], self.groups,
                                   feature_transform="log10p1", alphas=(0.01, 1, 100))
        x = np.column_stack([np.ones(16), np.log10(1 + self.p.to_numpy())])
        search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                              {"ridge__alpha": [0.01, 1.0, 100.0]},
                              cv=GroupKFold(4), scoring="neg_mean_absolute_error")
        search.fit(x, self.y.ERE, groups=self.groups)
        self.assertEqual(model["endpoint_models"][0]["alpha"], search.best_params_["ridge__alpha"])
        self.assertAlmostEqual(model["endpoint_models"][0]["inner_cv_mae"], -search.best_score_)

    def test_shuffled_rows_columns_and_extra_columns_preserve_predictions(self):
        model = fit_response_model(self.p, self.y, self.groups, background=self.bg,
                                   detections=self.flags, feature_mode="molecules_and_detection")
        expected = predict_response_model(self.p, model, background=self.bg, detections=self.flags)
        other_p = self.p.iloc[::-1, ::-1].assign(EXTRA=500.0)
        actual = predict_response_model(other_p, model, background=self.bg.iloc[::-1], detections=self.flags.iloc[::-1, ::-1])
        pd.testing.assert_frame_equal(actual, expected)
        self.assertFalse(actual.selected.any())

    def test_transformed_responses_are_inverted_exactly(self):
        transforms = {
            "none": lambda y: y,
            "log1p": np.expm1,
            "log10": lambda y: 10 ** y,
            "log10p1": lambda y: 10 ** y - 1,
        }
        for transform, inverse in transforms.items():
            model = fit_response_model(self.p, self.y, self.groups, response_transform=transform)
            pred = predict_response_model(self.p, model)
            np.testing.assert_allclose(pred.predicted_response, inverse(pred.predicted_model_scale))
        bad = self.y.copy()
        bad.iloc[0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            fit_response_model(self.p, bad, self.groups, response_transform="log10")
        bad.iloc[0, 0] = -1.0
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            fit_response_model(self.p, bad, self.groups, response_transform="log1p")

    def test_all_feature_modes_construct_correct_features(self):
        expected_features = {
            "background": 1, "total_p": 2, "molecules": 3,
            "total_p_and_detection": 4, "molecules_and_detection": 5,
        }
        for mode, count in expected_features.items():
            model = fit_response_model(self.p, self.y, self.groups, background=self.bg,
                                       detections=self.flags, feature_mode=mode)
            self.assertEqual(len(model["feature_names"]), count)
            self.assertEqual(len(predict_response_model(self.p, model, background=self.bg, detections=self.flags)), 32)

    def test_missing_background_detections_and_compounds_raise(self):
        model = fit_response_model(self.p, self.y, self.groups, background=self.bg,
                                   detections=self.flags, feature_mode="molecules_and_detection")
        with self.assertRaisesRegex(ValueError, "background measurements"):
            predict_response_model(self.p, model, detections=self.flags)
        with self.assertRaisesRegex(ValueError, "detection flags required"):
            predict_response_model(self.p, model, background=self.bg)
        with self.assertRaisesRegex(ValueError, "missing model compounds"):
            predict_response_model(self.p[["A"]], model, background=self.bg, detections=self.flags)
        wrong_flags = self.flags.copy()
        wrong_flags.iloc[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "0 or 1"):
            predict_response_model(self.p, model, background=self.bg, detections=wrong_flags)

    def test_missing_misaligned_or_duplicate_inputs_raise(self):
        with self.assertRaisesRegex(ValueError, "exactly the same sample IDs"):
            fit_response_model(self.p, self.y.iloc[:-1], self.groups)
        bad = self.p.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or nonfinite"):
            fit_response_model(bad, self.y, self.groups)
        bad = self.p.copy()
        bad.columns = [1, "1"]
        with self.assertRaisesRegex(ValueError, "column names collide"):
            fit_response_model(bad, self.y, self.groups)
        bad = self.p.copy()
        bad.index = [1, "1"] + self.ids[2:].tolist()
        with self.assertRaisesRegex(ValueError, "sample IDs collide"):
            fit_response_model(bad, self.y, self.groups)
        with self.assertRaisesRegex(ValueError, "two groups"):
            fit_response_model(self.p, self.y, self.groups.replace({g: "one" for g in self.groups.unique()}))

    def test_corrupt_artifact_is_rejected(self):
        original = fit_response_model(self.p, self.y, self.groups)
        corruptions = [
            ("schema_version", 2), ("schema_version", True),
            ("schema", "pickle"), ("feature_mode", "unknown"),
            ("feature_names", ["wrong"]), ("response_transform", "unknown"),
            ("concentration_unit", "ng/L"), ("endpoint_models", []),
        ]
        for key, value in corruptions:
            model = copy.deepcopy(original)
            model[key] = value
            with self.assertRaises(ValueError):
                predict_response_model(self.p, model)
        for key, value in [("scaler_scale", [0, 1, 1]), ("coefficients", [float("nan"), 1, 1]),
                           ("scaler_mean", [0]), ("intercept", float("inf")), ("alpha", -1)]:
            model = copy.deepcopy(original)
            model["endpoint_models"][0][key] = value
            with self.assertRaises(ValueError):
                predict_response_model(self.p, model)

    def test_new_unlabelled_samples_and_ties(self):
        model = fit_response_model(self.p, self.y, self.groups)
        future = pd.DataFrame({"A": [3., 3., 5.], "B": [2., 2., 4.]}, index=["new_b", "new_a", "new_c"])
        result = predict_response_model(future, model, budget=2)
        self.assertEqual(set(result.sample_id), set(future.index))
        for endpoint, rows in result.groupby("endpoint"):
            a = rows.set_index("sample_id").loc["new_a", "priority_rank"]
            b = rows.set_index("sample_id").loc["new_b", "priority_rank"]
            self.assertLess(a, b)
            self.assertEqual(int(rows.selected.sum()), 2)
        for budget in (0, -1, 4, True, 1.2):
            with self.assertRaisesRegex(ValueError, "budget"):
                predict_response_model(future, model, budget=budget)


if __name__ == "__main__":
    unittest.main()
