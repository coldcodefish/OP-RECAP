"""Scientific regression tests for transferable target-P accounting."""

import unittest

import numpy as np
import pandas as pd

from oprecap.phosphorus import convert_to_phosphorus, panel_coverage, summarize_coverage
from oprecap.treatment import pair_treatment, omission_analysis
from oprecap.validation import ValidationError


def _rows(observations):
    return pd.DataFrame(observations, columns=["sample_id", "compound", "nmol_p_l"])


def _pairs(*ids):
    return pd.DataFrame([(name, f"{name}_in", f"{name}_out") for name in ids], columns=[
        "comparison_id", "influent_sample_id", "effluent_sample_id"
    ])


class AccountingTests(unittest.TestCase):
    def setUp(self):
        # Synthetic compounds with exact molecular weights, not environmental data.
        self.compounds = pd.DataFrame({"compound": ["A", "B"], "molecular_weight_g_mol": [100.0, 200.0], "n_p": [1, 2]})

    def test_mass_and_analyte_molar_units_preserve_phosphorus(self):
        data = pd.DataFrame({
            "sample_id": ["ng", "ug", "mg", "two_p", "molar"],
            "compound": ["A", "A", "A", "B", "B"],
            "concentration": [100, 0.1, 0.0001, 100, 1],
            "unit": ["ng/L", "µg/L", "mg/L", "ng/L", "nmol/L"],
        })
        output = convert_to_phosphorus(data, self.compounds)
        np.testing.assert_allclose(output.nmol_p_l, [1, 1, 1, 1, 2])
        self.assertAlmostEqual(output.ug_p_l.iloc[0], 0.030973761998)

    def test_nd_is_an_explicit_sensitivity_assumption(self):
        data = pd.DataFrame({"sample_id": ["s"], "compound": ["A"], "concentration": [np.nan],
                             "unit": ["ng/L"], "detected": [False], "reporting_limit": [100]})
        with self.assertRaisesRegex(ValidationError, "censored measurements"):
            convert_to_phosphorus(data, self.compounds)
        half = convert_to_phosphorus(data, self.compounds, nd_policy="half_rl")
        upper = convert_to_phosphorus(data, self.compounds, nd_policy="rl")
        self.assertEqual(half.nmol_p_l.iloc[0], 0.5)
        self.assertEqual(upper.nmol_p_l.iloc[0], 1.0)
        self.assertTrue(half.was_censored.iloc[0])
        self.assertEqual(half.concentration_source.iloc[0], "nd_half_rl")
        with self.assertRaisesRegex(ValidationError, "missing concentration"):
            convert_to_phosphorus(data.drop(columns="detected"), self.compounds, nd_policy="zero")

    def test_sample_mean_and_pooled_coverage_answer_different_questions(self):
        rows = _rows([("s1", "A", 9), ("s1", "B", 1), ("s2", "A", 1), ("s2", "B", 99)])
        coverage = panel_coverage(rows, ["A"])
        summary = summarize_coverage(coverage)
        np.testing.assert_allclose(coverage.coverage_fraction, [0.9, 0.01])
        self.assertAlmostEqual(summary["mean_sample_coverage_fraction"], 0.455)
        self.assertAlmostEqual(summary["pooled_coverage_fraction"], 10 / 110)

    def test_missing_measurement_is_not_zero_coverage(self):
        incomplete = _rows([("s1", "A", 9), ("s1", "B", 1), ("s2", "A", 0)])
        with self.assertRaisesRegex(ValidationError, "absent row is not a nondetection"):
            panel_coverage(incomplete, ["A"])
        zero = panel_coverage(_rows([("s", "A", 0), ("s", "B", 0)]), ["A"])
        self.assertTrue(np.isnan(zero.coverage_fraction.iloc[0]))
        self.assertEqual(zero.status.iloc[0], "zero_reference_p")
        self.assertIsNone(summarize_coverage(zero)["mean_sample_coverage_fraction"])

    def test_product_omission_can_reverse_treatment_ranking(self):
        rows = _rows([
            ("first_in", "P", 20), ("first_in", "D", 80), ("first_out", "P", 2), ("first_out", "D", 72),
            ("second_in", "P", 80), ("second_in", "D", 20), ("second_out", "P", 40), ("second_out", "D", 10),
        ])
        output = pair_treatment(rows, _pairs("first", "second"), "P", "D")
        np.testing.assert_allclose(output.parent_decline_fraction, [0.9, 0.5])
        np.testing.assert_allclose(output.pair_decline_fraction, [0.26, 0.5])
        np.testing.assert_allclose(output.omission_bias_percentage_points, [64, 0], atol=1e-12)
        np.testing.assert_allclose(output.identity_residual, [0, 0], atol=1e-14)

    def test_high_product_share_can_have_no_omission_bias(self):
        rows = _rows([("s_in", "P", 7), ("s_in", "D", 93), ("s_out", "P", 0.35), ("s_out", "D", 4.65)])
        output = pair_treatment(rows, _pairs("s"), "P", "D").iloc[0]
        self.assertAlmostEqual(output.product_influent_p_fraction, 0.93)
        self.assertAlmostEqual(output.omission_bias_percentage_points, 0)

    def test_direction_reversal_is_retained_and_negative_declines_not_clipped(self):
        rows = _rows([("s_in", "P", 90), ("s_in", "D", 10), ("s_out", "P", 81), ("s_out", "D", 25)])
        output = pair_treatment(rows, _pairs("s"), "P", "D").iloc[0]
        self.assertAlmostEqual(output.parent_decline_fraction, 0.10)
        self.assertAlmostEqual(output.product_decline_fraction, -1.50)
        self.assertAlmostEqual(output.pair_decline_fraction, -0.06)
        self.assertTrue(output.direction_reversal)
        self.assertAlmostEqual(output.omission_bias_percentage_points, 16)

    def test_zero_inlet_product_allows_direct_bias_but_not_identity(self):
        rows = _rows([("s_in", "P", 100), ("s_in", "D", 0), ("s_out", "P", 20), ("s_out", "D", 30)])
        output = pair_treatment(rows, _pairs("s"), "P", "D").iloc[0]
        self.assertAlmostEqual(output.omission_bias_percentage_points, 30)
        self.assertTrue(np.isnan(output.product_decline_fraction))
        self.assertTrue(np.isnan(output.identity_residual))
        self.assertEqual(output.status, "zero_product_influent")

    def test_general_omission_reports_influence_rather_than_only_mass_share(self):
        rows = _rows([("s_in", "A", 100), ("s_in", "B", 100), ("s_in", "C", 800),
                      ("s_out", "A", 10), ("s_out", "B", 110), ("s_out", "C", 400)])
        output = omission_analysis(rows, _pairs("s")).set_index("omitted_compound")
        self.assertAlmostEqual(output.loc["A", "omission_bias_percentage_points"], -4.6666666667)
        self.assertAlmostEqual(output.loc["B", "omission_bias_percentage_points"], 6.4444444444)
        self.assertAlmostEqual(output.loc["C", "omission_bias_percentage_points"], -8.0)
        self.assertEqual(output.influence_rank.to_dict(), {"A": 3, "B": 2, "C": 1})
        np.testing.assert_allclose(output.identity_residual, [0, 0, 0], atol=1e-14)

    def test_invalid_chemistry_rejected(self):
        for column, value in [("concentration", -1), ("concentration", np.inf),
                              ("concentration", "not a number"), ("unit", "ng P/L"),
                              ("compound", "unknown")]:
            with self.subTest(column=column, value=value):
                data = pd.DataFrame({"sample_id": ["s"], "compound": ["A"], "concentration": [100], "unit": ["ng/L"]})
                data[column] = value
                with self.assertRaises(ValidationError):
                    convert_to_phosphorus(data, self.compounds)

    def test_invalid_metadata_rejected(self):
        for column, value in [("molecular_weight_g_mol", 0), ("molecular_weight_g_mol", np.inf),
                              ("n_p", 0), ("n_p", 1.5), ("n_p", np.nan), ("n_p", 2**63)]:
            with self.subTest(column=column, value=value):
                metadata = self.compounds.copy().astype({column: float})
                metadata.loc[0, column] = value
                data = pd.DataFrame({"sample_id": ["s"], "compound": ["A"], "concentration": [100], "unit": ["ng/L"]})
                with self.assertRaises(ValidationError):
                    convert_to_phosphorus(data, metadata)

    def test_duplicate_rows_and_incomplete_pairing_rejected(self):
        data = pd.DataFrame({"sample_id": ["s", "s"], "compound": ["A", "A"],
                             "concentration": [100, 200], "unit": ["ng/L", "ng/L"]})
        with self.assertRaisesRegex(ValidationError, "duplicate"):
            convert_to_phosphorus(data, self.compounds)
        with self.assertRaisesRegex(ValidationError, "missing"):
            pair_treatment(_rows([("s_in", "P", 1), ("s_in", "D", 1), ("s_out", "P", 0.2)]), _pairs("s"), "P", "D")


if __name__ == "__main__":
    unittest.main()
