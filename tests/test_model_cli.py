"""End-to-end training and prediction using the public CSV command line."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from oprecap.cli import main
from oprecap.model import predict_response_model
from oprecap.phosphorus import convert_to_phosphorus


class ResponseModelCommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="oprecap_model_cli_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.compounds = pd.DataFrame({"compound": ["A", "B"],
                                       "molecular_weight_g_mol": [100., 200.], "n_p": [1, 2]})
        self.compounds.to_csv(self.root / "compounds.csv", index=False)
        training = []
        ids = [f"{i:03d}" for i in range(16)]
        for i, sample in enumerate(ids):
            for compound in ["A", "B"]:
                detected = not (compound == "B" and i % 5 == 0)
                training.append({"sample_id": sample, "compound": compound,
                                 "concentration": (i + 1) * (10 if compound == "A" else 3) if detected else np.nan,
                                 "unit": "ng/L", "detected": detected, "reporting_limit": 2.})
        pd.DataFrame(training).to_csv(self.root / "chemistry.csv", index=False)
        pd.DataFrame({"sample_id": ids, "region": np.repeat(["g0", "g1", "g2", "g3"], 4),
                      "ERE": 1. + np.arange(16) * .2, "ERa": 1. + np.arange(16) ** 2 * .03,
                      "toc": 1. + np.arange(16) % 5}).to_csv(self.root / "samples.csv", index=False)
        future = []
        for i, sample in enumerate(["090", "091", "092", "093"]):
            for compound in ["A", "B"]:
                future.append({"sample_id": sample, "compound": compound,
                               "concentration": (i + 2) * (15 if compound == "A" else 9),
                               "unit": "ng/L", "detected": True, "reporting_limit": 2.})
        self.future = pd.DataFrame(future)
        self.future.to_csv(self.root / "future_chemistry.csv", index=False)
        self.future_meta = pd.DataFrame({"sample_id": ["090", "091", "092", "093"], "toc": [3., 5., 2., 6.]})
        self.future_meta.to_csv(self.root / "future_samples.csv", index=False)

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([str(arg) for arg in args])
        return code, stdout.getvalue(), stderr.getvalue()

    def fit(self):
        result = self.run_cli(
            "fit-model", "--chemistry", self.root / "chemistry.csv",
            "--compounds", self.root / "compounds.csv", "--samples", self.root / "samples.csv",
            "--responses", "ERE,ERa", "--background", "toc",
            "--feature-mode", "molecules_and_detection", "--feature-transform", "log10p1",
            "--response-transform", "log10", "--alphas", "0.1,1", "--nd-policy", "half_rl",
            "--out", self.root / "fitted")
        self.assertEqual(result[0], 0, result[2])
        return self.root / "fitted" / "response_model.json"

    def predict_args(self, model, out, *, metadata=True, compounds=None):
        args = ["predict", "--chemistry", self.root / "future_chemistry.csv",
                "--compounds", compounds or self.root / "compounds.csv", "--model", model,
                "--budget", "2", "--nd-policy", "half_rl", "--out", out]
        if metadata:
            args += ["--samples", self.root / "future_samples.csv"]
        return args

    def test_fit_predict_new_samples_two_endpoints_and_inverse_scale(self):
        model_path = self.fit()
        model = json.loads(model_path.read_text())
        self.assertEqual(model["response_transform"], "log10")
        self.assertEqual(model["feature_mode"], "molecules_and_detection")
        self.assertEqual(model["nd_policy"], "half_rl")
        self.assertEqual(len(model["compound_properties"]), 2)
        self.assertIn("detected:A", model["feature_names"])
        self.assertIn("detected:B", model["feature_names"])
        out = self.root / "predicted"
        result = self.run_cli(*self.predict_args(model_path, out))
        self.assertEqual(result[0], 0, result[2])
        pred = pd.read_csv(out / "predictions.csv", dtype={"sample_id": str})
        self.assertEqual(set(pred.sample_id), {"090", "091", "092", "093"})
        self.assertEqual(set(pred.endpoint), {"ERE", "ERa"})
        self.assertTrue(pred.groupby("endpoint").selected.sum().eq(2).all())
        np.testing.assert_allclose(pred.predicted_response, 10 ** pred.predicted_model_scale)
        self.assertTrue(np.isfinite(pred.predicted_response).all())
        # Match the CLI output to an independently assembled public Python input.
        used = convert_to_phosphorus(self.future, self.compounds, nd_policy="half_rl")
        p = used.pivot(index="sample_id", columns="compound", values="nmol_p_l")
        flags = used.pivot(index="sample_id", columns="compound", values="detected").astype(int)
        expected = predict_response_model(p, model, background=self.future_meta.set_index("sample_id"),
                                          detections=flags, budget=2)
        pd.testing.assert_frame_equal(pred, expected)
        self.assertTrue((out / "run.json").exists())
        self.assertTrue((self.root / "fitted" / "run.json").exists())

    def test_prediction_reports_missing_required_background(self):
        model_path = self.fit()
        result = self.run_cli(*self.predict_args(model_path, self.root / "missing_bg", metadata=False))
        self.assertEqual(result[0], 2)
        self.assertIn("background columns", result[2])
        self.assertFalse((self.root / "missing_bg" / "predictions.csv").exists())

    def test_prediction_rejects_changed_molecular_properties(self):
        model_path = self.fit()
        for column, value in [("molecular_weight_g_mol", 101.), ("n_p", 3)]:
            changed = self.compounds.copy()
            changed.loc[0, column] = value
            path = self.root / f"changed_{column}.csv"
            changed.to_csv(path, index=False)
            out = self.root / f"bad_{column}"
            result = self.run_cli(*self.predict_args(model_path, out, compounds=path))
            self.assertEqual(result[0], 2)
            self.assertIn("compound property has changed", result[2])
            self.assertFalse((out / "predictions.csv").exists())

    def test_overwrite_explicitly_replaces_previous_prediction_output(self):
        model_path = self.fit()
        out = self.root / "predicted"
        args = self.predict_args(model_path, out)
        first = self.run_cli(*args)
        self.assertEqual(first[0], 0, first[2])
        (out / "predictions.csv").write_text("previous output\n", encoding="utf-8")
        second = self.run_cli(*args)
        self.assertEqual(second[0], 2)
        self.assertIn("not empty", second[2])
        overwrite = self.run_cli(*args, "--overwrite")
        self.assertEqual(overwrite[0], 0, overwrite[2])
        self.assertEqual(len(pd.read_csv(out / "predictions.csv")), 8)
        self.assertTrue(json.loads((out / "run.json").read_text())["arguments"]["overwrite"])


if __name__ == "__main__":
    unittest.main()
