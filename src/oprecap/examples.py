"""Small, explicitly synthetic data for learning the interface, not paper evidence."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_templates(destination: str | Path) -> dict[str, Path]:
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=True)
    schemas = {
        "compounds.csv": ["compound", "molecular_weight_g_mol", "n_p"],
        "chemistry.csv": ["sample_id", "compound", "concentration", "unit", "detected", "reporting_limit"],
        "samples.csv": ["sample_id", "region", "response", "toc", "other_pollutant_sum"],
        "pairs.csv": ["comparison_id", "influent_sample_id", "effluent_sample_id"],
    }
    for name, columns in schemas.items():
        pd.DataFrame(columns=columns).to_csv(path / name, index=False)
    (path / "README.txt").write_text(
        "Fill these templates with your own data. Empty cells are not zeros.\n"
        "Concentrations refer to analyte mass unless unit explicitly states analyte molarity.\n"
        "Use one row per sample and compound. Same-sample biological measurements belong in samples.csv.\n"
        "response is oriented so larger values mean the chosen response of interest.\n"
        "region identifies a geographical/campaign grouping. Do not treat repeated samples as independent.\n"
        "toc and other_pollutant_sum are optional background covariates.\n"
        "If retaining the detected column, enter true for every quantified row and false for nondetects.\n"
        "Delete the detected column only when all rows are quantified.\n"
        "A future_samples.csv table should contain sample_id and any fitted background columns, but no response is required.\n"
        "For pairs, both endpoint IDs must occur in chemistry.csv.\n",
        encoding="utf-8",
    )
    return {name: path / name for name in schemas}


def write_synthetic_example(destination: str | Path, seed: int = 31415) -> dict[str, Path]:
    """Write invented 48-water and three-treatment-pair examples with a fixed seed."""
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    names = ["A_PARENT", "A_PRODUCT", "B_ESTER", "C_ESTER", "D_PHOSPHONATE", "E_MARKER"]
    mw = np.array([326.28, 250.19, 285.49, 398.48, 573.20, 266.32])
    n_p = np.array([1, 1, 1, 1, 5, 1])
    compounds = pd.DataFrame({"compound": names, "molecular_weight_g_mol": mw, "n_p": n_p})
    compounds.to_csv(path / "compounds.csv", index=False)
    ids = [f"S{i + 1:03d}" for i in range(48)]
    region_id = np.repeat(np.arange(6), 8)
    raw = rng.lognormal(mean=4.2, sigma=0.8, size=(48, 6))
    raw[:, 2] *= 1 + region_id * 0.5
    raw[:, 5] *= 1 + region_id * 0.2
    censored = rng.random((48, 6)) < 0.04
    raw[censored] = rng.uniform(0.05, 1.95, int(censored.sum()))
    toc = rng.uniform(1.2, 5.0, 48)
    other = rng.lognormal(5.5, 0.4, 48)
    response = np.maximum(0.0, 0.25 * toc + 2.0 * np.log1p(raw[:, 5] / mw[5])
                          + 0.18 * region_id + rng.normal(0, 0.12, 48))
    rows = []
    for i, sample in enumerate(ids):
        for j, compound in enumerate(names):
            rows.append({"sample_id": sample, "compound": compound,
                         "concentration": np.nan if censored[i, j] else raw[i, j],
                         "unit": "ng/L", "detected": not censored[i, j], "reporting_limit": 2.0})
    pd.DataFrame(rows).to_csv(path / "chemistry.csv", index=False)
    pd.DataFrame({"sample_id": ids, "region": [f"Region_{i+1}" for i in region_id],
                  "response": response, "toc": toc, "other_pollutant_sum": other}).to_csv(path / "samples.csv", index=False)

    # These values deliberately illustrate three analytically known conditions.
    # Units here are analyte nmol/L, so unequal molecular masses do not hide arithmetic.
    specs = [
        ("SYN_BIAS", (8.0, 2.0), (0.8, 3.0)),
        ("SYN_EQUAL_DECLINE", (1.0, 9.0), (0.5, 4.5)),
        ("SYN_DIRECTION_REVERSAL", (10.0, 5.0), (9.0, 7.0)),
    ]
    pairs, pair_chemistry = [], []
    for comparison, inlet, outlet in specs:
        pairs.append({"comparison_id": comparison, "influent_sample_id": comparison + "_IN",
                      "effluent_sample_id": comparison + "_OUT"})
        for suffix, vals in [("IN", inlet), ("OUT", outlet)]:
            for compound, val in zip(names[:2], vals):
                pair_chemistry.append({"sample_id": comparison + "_" + suffix, "compound": compound,
                                       "concentration": val, "unit": "nmol/L", "detected": True,
                                       "reporting_limit": 0})
    pd.DataFrame(pairs).to_csv(path / "pairs.csv", index=False)
    pd.DataFrame(pair_chemistry).to_csv(path / "treatment_chemistry.csv", index=False)
    # A separate simulated future batch has no response column.
    future = []
    for i in range(12):
        for j, compound in enumerate(names):
            future.append({"sample_id": f"F{i+1:03d}", "compound": compound,
                           "concentration": float(rng.lognormal(4.3, 0.8)), "unit": "ng/L",
                           "detected": True, "reporting_limit": 2.0})
    pd.DataFrame(future).to_csv(path / "future_chemistry.csv", index=False)
    pd.DataFrame({"sample_id": [f"F{i+1:03d}" for i in range(12)],
                  "toc": rng.uniform(1.2, 5.0, 12),
                  "other_pollutant_sum": rng.lognormal(5.5, 0.4, 12)}).to_csv(path / "future_samples.csv", index=False)
    (path / "SYNTHETIC_DATA_NOTICE.txt").write_text(
        "All observations and chemical labels in this example are SYNTHETIC.\n"
        "They were invented to exercise the software and are not manuscript evidence.\n"
        "They do not estimate field performance, toxicity, bioavailability or phosphorus removal.\n"
        f"Generator: oprecap.examples.write_synthetic_example, seed={seed}.\n"
        "This toolkit contains no manuscript or third-party observation archive.\n",
        encoding="utf-8",
    )
    return {p.name: p for p in path.glob("*.csv")}
