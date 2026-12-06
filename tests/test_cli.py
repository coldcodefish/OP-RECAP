"""End-to-end checks of the public CSV/CLI interface on small synthetic data."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from oprecap.cli import main
from oprecap.examples import write_synthetic_example


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="oprecap_cli_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.compounds = pd.DataFrame({
            "compound": ["A", "B", "C"],
            "molecular_weight_g_mol": [100.0, 200.0, 400.0],
            "n_p": [1, 2, 1],
        })
        self.compounds.to_csv(self.data / "compounds.csv", index=False)

    def run_cli(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([str(argument) for argument in arguments])
        return code, stdout.getvalue(), stderr.getvalue()

    def write_training_data(self):
        # A discriminates the high-response waters. B ranks them in reverse.
        # C ties all samples and has less P coverage than A.
        chemistry = []
        values = [[8, 0.5, 1], [6, 1, 1], [2, 5, 1], [1, 6, 1]]
        for sample, concentrations in zip(["001", "002", "003", "004"], values):
            for compound, concentration in zip(["A", "B", "C"], concentrations):
                chemistry.append({"sample_id": sample, "compound": compound,
                                  "concentration": concentration, "unit": "nmol/L"})
        pd.DataFrame(chemistry).to_csv(self.data / "chemistry.csv", index=False)
        pd.DataFrame({"sample_id": ["001", "002", "003", "004"],
                      "response": [8.0, 7.0, 1.0, 0.0]}).to_csv(self.data / "samples.csv", index=False)
        # Future observations deliberately have no responses and only compound A.
        pd.DataFrame({"sample_id": ["010", "011", "012"], "compound": ["A"] * 3,
                      "concentration": [1.0, 5.0, 3.0], "unit": ["nmol/L"] * 3}).to_csv(
            self.data / "future.csv", index=False)

    def fit_panel(self, nd_policy="error"):
        self.write_training_data()
        out = self.root / "fitted"
        result = self.run_cli(
            "fit-panel", "--chemistry", self.data / "chemistry.csv",
            "--compounds", self.data / "compounds.csv", "--samples", self.data / "samples.csv",
            "--panel-size", "1", "--budget", "2", "--high-response-fraction", "0.5",
            "--nd-policy", nd_policy, "--out", out,
        )
        self.assertEqual(result[0], 0, result[2])
        return out / "selected_panel.json"

    def test_init_writes_blank_templates_without_invented_measurements(self):
        out = self.root / "templates"
        result = self.run_cli("init", "--out", out)
        self.assertEqual(result[0], 0, result[2])
        for name in ("compounds.csv", "chemistry.csv", "samples.csv", "pairs.csv"):
            self.assertTrue(pd.read_csv(out / name).empty)
        self.assertEqual(pd.read_csv(out / "compounds.csv").columns.tolist(),
                         ["compound", "molecular_weight_g_mol", "n_p"])
        self.assertTrue((out / "run.json").exists())

    def test_treatment_end_to_end_preserves_known_bias_and_direction(self):
        synthetic = self.root / "synthetic"
        write_synthetic_example(synthetic)
        out = self.root / "treatment"
        result = self.run_cli(
            "treatment", "--chemistry", synthetic / "treatment_chemistry.csv",
            "--compounds", synthetic / "compounds.csv", "--pairs", synthetic / "pairs.csv",
            "--parent", "A_PARENT", "--product", "A_PRODUCT", "--out", out,
        )
        self.assertEqual(result[0], 0, result[2])
        pairs = pd.read_csv(out / "pair_treatment.csv").set_index("comparison_id")
        self.assertAlmostEqual(pairs.loc["SYN_BIAS", "parent_decline_fraction"], 0.9)
        self.assertAlmostEqual(pairs.loc["SYN_BIAS", "pair_decline_fraction"], 0.62)
        self.assertAlmostEqual(pairs.loc["SYN_BIAS", "omission_bias_percentage_points"], 28)
        self.assertAlmostEqual(pairs.loc["SYN_EQUAL_DECLINE", "omission_bias_percentage_points"], 0)
        self.assertAlmostEqual(pairs.loc["SYN_DIRECTION_REVERSAL", "pair_decline_fraction"], -1 / 15)
        self.assertTrue(pairs.loc["SYN_DIRECTION_REVERSAL", "direction_reversal"])
        self.assertEqual(len(pd.read_csv(out / "omission_influence.csv")), 6)
        record = json.loads((out / "run.json").read_text())
        chemistry_bytes = (synthetic / "treatment_chemistry.csv").read_bytes()
        self.assertEqual(record["inputs"]["chemistry"]["sha256"], hashlib.sha256(chemistry_bytes).hexdigest())
        self.assertEqual(record["inputs"]["chemistry"]["bytes"], len(chemistry_bytes))
        self.assertNotIn(str(self.root), json.dumps(record))

    def test_fit_panel_and_rank_new_unlabeled_waters(self):
        model_path = self.fit_panel()
        model = json.loads(model_path.read_text())
        self.assertEqual(model["compounds"], ["A"])
        self.assertFalse(model["fit_statistics_are_validation"])
        self.assertEqual(model["compound_properties"][0]["n_p"], 1)
        out = self.root / "ranked"
        result = self.run_cli(
            "rank", "--chemistry", self.data / "future.csv", "--compounds", self.data / "compounds.csv",
            "--model", model_path, "--budget", "2", "--out", out,
        )
        self.assertEqual(result[0], 0, result[2])
        ranked = pd.read_csv(out / "ranked_samples.csv", dtype={"sample_id": str})
        self.assertEqual(ranked.sample_id.tolist(), ["011", "012", "010"])
        self.assertEqual(ranked.loc[ranked.selected, "sample_id"].tolist(), ["011", "012"])
        np.testing.assert_allclose(ranked.score_nmol_p_L, [5, 3, 1])
        # Leading zeros must survive input parsing, P conversion, and output.
        used = pd.read_csv(self.root / "fitted" / "phosphorus_used.csv", dtype={"sample_id": str})
        self.assertEqual(set(used.sample_id), {"001", "002", "003", "004"})

    def test_censored_concentration_requires_explicit_policy(self):
        path = self.data / "censored.csv"
        pd.DataFrame({"sample_id": ["001"], "compound": ["A"], "concentration": [np.nan],
                      "unit": ["ng/L"], "detected": [False], "reporting_limit": [4.0]}).to_csv(path, index=False)
        strict_out = self.root / "strict"
        strict = self.run_cli("phosphorus", "--chemistry", path, "--compounds", self.data / "compounds.csv", "--out", strict_out)
        self.assertEqual(strict[0], 2)
        self.assertIn("censored measurements", strict[2])
        self.assertFalse((strict_out / "run.json").exists())
        substituted_out = self.root / "substituted"
        substituted = self.run_cli(
            "phosphorus", "--chemistry", path, "--compounds", self.data / "compounds.csv",
            "--nd-policy", "half_rl", "--out", substituted_out,
        )
        self.assertEqual(substituted[0], 0, substituted[2])
        used = pd.read_csv(substituted_out / "phosphorus_used.csv")
        self.assertAlmostEqual(used.nmol_p_l.iloc[0], 0.02)
        self.assertEqual(used.concentration_source.iloc[0], "nd_half_rl")
        self.assertEqual(json.loads((substituted_out / "run.json").read_text())["arguments"]["nd_policy"], "half_rl")

    def test_future_ranking_rejects_changed_nd_policy_even_without_censored_rows(self):
        model = self.fit_panel(nd_policy="half_rl")
        result = self.run_cli(
            "rank", "--chemistry", self.data / "future.csv", "--compounds", self.data / "compounds.csv",
            "--model", model, "--budget", "1", "--out", self.root / "bad_policy",
        )
        self.assertEqual(result[0], 2)
        self.assertIn("ND policy differs", result[2])
        accepted = self.run_cli(
            "rank", "--chemistry", self.data / "future.csv", "--compounds", self.data / "compounds.csv",
            "--model", model, "--nd-policy", "half_rl", "--budget", "1", "--out", self.root / "same_policy",
        )
        self.assertEqual(accepted[0], 0, accepted[2])

    def test_future_ranking_rejects_frozen_metadata_mismatch(self):
        model = self.fit_panel()
        for column, changed in [("molecular_weight_g_mol", 101), ("n_p", 2)]:
            with self.subTest(column=column):
                metadata = self.compounds.copy()
                metadata.loc[metadata.compound.eq("A"), column] = changed
                path = self.data / f"altered_{column}.csv"
                metadata.to_csv(path, index=False)
                out = self.root / f"mismatch_{column}"
                result = self.run_cli(
                    "rank", "--chemistry", self.data / "future.csv", "--compounds", path,
                    "--model", model, "--budget", "1", "--out", out,
                )
                self.assertEqual(result[0], 2)
                self.assertIn("Frozen panel compound property has changed", result[2])
                self.assertFalse((out / "ranked_samples.csv").exists())

    def test_one_sided_parent_product_argument_is_rejected(self):
        synthetic = self.root / "synthetic"
        write_synthetic_example(synthetic)
        result = self.run_cli(
            "treatment", "--chemistry", synthetic / "treatment_chemistry.csv",
            "--compounds", synthetic / "compounds.csv", "--pairs", synthetic / "pairs.csv",
            "--parent", "A_PARENT", "--out", self.root / "invalid_pair",
        )
        self.assertEqual(result[0], 2)
        self.assertIn("Provide both --parent and --product", result[2])

    def test_synthetic_example_is_reproducible_and_labeled(self):
        first, second = self.root / "first", self.root / "second"
        write_synthetic_example(first, seed=31415)
        write_synthetic_example(second, seed=31415)
        for path in first.glob("*.csv"):
            self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
        self.assertIn("SYNTHETIC", (first / "SYNTHETIC_DATA_NOTICE.txt").read_text())
        self.assertNotIn("response", pd.read_csv(first / "future_chemistry.csv").columns)


if __name__ == "__main__":
    unittest.main()
