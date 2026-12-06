"""Base-10 transforms preserve scale, grouping and response criteria."""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oprecap.prediction import compare_information


class TransformOptionTests(unittest.TestCase):
    def setUp(self):
        ids = [f"s{i:02d}" for i in range(12)]
        self.p = pd.DataFrame({"A": np.arange(12.), "B": 1 + np.arange(12.) % 3}, index=ids)
        self.y = pd.DataFrame({"response": 1 + np.arange(12.) * .2}, index=ids)
        self.groups = pd.Series(np.repeat(["g0", "g1", "g2"], 4), index=ids)

    def test_base10_feature_and_response_transforms_match_direct_fit(self):
        for response_transform, forward in [("log10", np.log10), ("log10p1", lambda x: np.log10(1 + x))]:
            result = compare_information(self.p, self.y, self.groups,
                feature_transform="log10p1", response_transform=response_transform,
                alphas=(.1,), budget=3, bootstrap_repeats=0, positive_threshold=2.)
            pred = result["predictions"]
            self.assertTrue(np.isfinite(pred.predicted_model_scale).all())
            for model, rows in pred.groupby("model"):
                rows = rows.set_index("sample_id").loc[self.p.index]
                np.testing.assert_allclose(rows.observed_model_scale, forward(self.y.response))
            x = np.column_stack([np.ones(12), np.log10(1 + self.p.to_numpy())])
            train = self.groups.ne("g1")
            expected = make_pipeline(StandardScaler(), Ridge(alpha=.1)).fit(x[train], forward(self.y.response[train])).predict(x[~train])
            actual = pred.query("group == 'g1' and model == 'background_plus_molecules'").sort_values("sample_id")
            np.testing.assert_allclose(actual.predicted_model_scale, expected, atol=1e-12, rtol=1e-12)
            self.assertTrue(result["metrics"].positive_count.eq(self.y.response.ge(2.).sum()).all())

    def test_log10_requires_positive_responses(self):
        for value in (0., -1.):
            bad = self.y.copy()
            bad.iloc[0, 0] = value
            with self.assertRaises(ValueError):
                compare_information(self.p, bad, self.groups, response_transform="log10", budget=3, bootstrap_repeats=0)

    def test_log10p1_accepts_zero_and_rejects_negative_responses(self):
        y = self.y.copy()
        y.iloc[0, 0] = 0.
        result = compare_information(self.p, y, self.groups, feature_transform="log10p1",
                                     response_transform="log10p1", alphas=(1.,), budget=3, bootstrap_repeats=0)
        self.assertTrue(np.isfinite(result["predictions"].predicted_model_scale).all())
        y.iloc[0, 0] = -.1
        with self.assertRaises(ValueError):
            compare_information(self.p, y, self.groups, response_transform="log10p1", budget=3, bootstrap_repeats=0)


if __name__ == "__main__":
    unittest.main()
