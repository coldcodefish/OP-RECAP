"""Molecularly resolved phosphorus accounting for measured target compounds.

Converting to phosphorus does not make an incomplete target panel a total-P
measurement. The reported pools contain only the explicitly specified and
measured compounds. No unmeasured product or environmental compartment is
imputed by these functions.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .validation import (
    ValidationError,
    boolean_column,
    compound_list,
    identifier_column,
    numeric_column,
    require_columns,
    validate_compounds,
    validate_phosphorus_rows,
)


ATOMIC_MASS_P_G_MOL = 30.973761998
ND_POLICIES = ("error", "zero", "half_rl", "rl")


def _normalize_units(units: pd.Series) -> pd.Series:
    if units.isna().any():
        raise ValidationError("unit contains missing values")
    normalized = (
        units.astype(str).str.strip().str.lower().str.replace("µ", "u", regex=False)
        .str.replace("μ", "u", regex=False).str.replace(" ", "", regex=False)
    )
    names = {"ng/l": "ng/L", "ug/l": "ug/L", "mg/l": "mg/L", "nmol/l": "nmol/L"}
    invalid = ~normalized.isin(names)
    if invalid.any():
        examples = ", ".join(units[invalid].astype(str).unique()[:5])
        raise ValidationError(
            f"unsupported concentration unit: {examples}. Use ng/L, ug/L, mg/L or "
            "nmol/L of the analyte, not ng P/L or total phosphorus"
        )
    return normalized.map(names)


def convert_to_phosphorus(
    chemistry: pd.DataFrame,
    compounds: pd.DataFrame,
    nd_policy: str = "error",
) -> pd.DataFrame:
    """Convert analyte concentrations to nmol P/L while retaining molecular IDs.

    Parameters
    ----------
    chemistry:
        Long table with sample_id, compound, concentration, unit. Optional
        detected is an explicit boolean. A missing concentration without a
        detected=False flag is an error. reporting_limit uses the same unit as
        concentration on that row.
    compounds:
        One row per compound with molecular_weight_g_mol and integer n_p.
    nd_policy:
        error (default) rejects censored rows. zero, half_rl, and rl explicitly
        substitute 0, RL/2, or RL for detected=False rows. Substitutions are
        sensitivity assumptions, not measured concentrations. RL must be
        finite and positive for half_rl and rl.

    Returns
    -------
    A copy of chemistry with metadata, concentration_used, ng_per_l,
    nmol_p_l, ug_p_l, was_censored, and concentration_source. For mass inputs,
    nmol_p_l = concentration_ng_l / molecular_weight_g_mol * n_p. nmol/L inputs
    are analyte molarity and are multiplied by n_p. A zero is never supplied
    for an unknown or missing analyte row.
    """
    if nd_policy not in ND_POLICIES:
        raise ValidationError(f"nd_policy must be one of {', '.join(ND_POLICIES)}")
    require_columns(chemistry, ["sample_id", "compound", "concentration", "unit"], "chemistry")
    if chemistry.empty:
        raise ValidationError("chemistry cannot be empty")
    metadata = validate_compounds(compounds)
    result = chemistry.copy().reset_index(drop=True)
    result["sample_id"] = identifier_column(result["sample_id"], "sample_id")
    result["compound"] = identifier_column(result["compound"], "compound")
    if result.duplicated(["sample_id", "compound"]).any():
        raise ValidationError(
            "duplicate sample_id×compound records: aggregate replicates explicitly first"
        )
    known = metadata.set_index("compound")
    unknown = sorted(set(result["compound"]) - set(known.index))
    if unknown:
        raise ValidationError(f"compound metadata missing for: {', '.join(unknown)}")
    result["unit"] = _normalize_units(result["unit"])
    concentration = numeric_column(result["concentration"], "concentration", allow_missing=True, minimum=0)
    detected = (
        boolean_column(result["detected"], "detected")
        if "detected" in result else pd.Series(True, index=result.index)
    )
    if (detected & concentration.isna()).any():
        raise ValidationError(
            "a detected or unflagged row has a missing concentration. Explicitly flag "
            "censored rows detected=False and choose an ND policy"
        )
    censored = ~detected
    reporting_limit = (
        numeric_column(result["reporting_limit"], "reporting_limit", allow_missing=True, minimum=0)
        if "reporting_limit" in result else pd.Series(np.nan, index=result.index)
    )
    if (censored & reporting_limit.notna() & concentration.gt(reporting_limit)).any():
        raise ValidationError("a censored row's concentration exceeds its reporting_limit")
    if censored.any() and nd_policy == "error":
        raise ValidationError(
            "censored measurements are present. Set nd_policy explicitly to zero, half_rl "
            "or rl and report the substitution assumption"
        )
    used = concentration.copy()
    if censored.any():
        if nd_policy in ("half_rl", "rl"):
            if (censored & (reporting_limit.isna() | reporting_limit.le(0))).any():
                raise ValidationError("censored rows require a positive reporting_limit for this ND policy")
            used.loc[censored] = reporting_limit.loc[censored] * (0.5 if nd_policy == "half_rl" else 1.0)
        elif nd_policy == "zero":
            used.loc[censored] = 0.0
    result["concentration"] = concentration
    result["detected"] = detected
    result["molecular_weight_g_mol"] = result["compound"].map(known["molecular_weight_g_mol"])
    result["n_p"] = result["compound"].map(known["n_p"])
    mass_scale = result["unit"].map({"ng/L": 1.0, "ug/L": 1e3, "mg/L": 1e6, "nmol/L": 1.0})
    mass_scale.loc[result["unit"].eq("nmol/L")] = result.loc[
        result["unit"].eq("nmol/L"), "molecular_weight_g_mol"
    ]
    result["concentration_used"] = used
    result["ng_per_l"] = used * mass_scale
    result["nmol_p_l"] = result["ng_per_l"] / result["molecular_weight_g_mol"] * result["n_p"]
    result["ug_p_l"] = result["nmol_p_l"] * ATOMIC_MASS_P_G_MOL / 1e3
    if not np.isfinite(result[["ng_per_l", "nmol_p_l", "ug_p_l"]].to_numpy()).all():
        raise ValidationError("unit conversion overflowed. Check concentrations and molecular weights")
    result["was_censored"] = censored
    result["concentration_source"] = np.where(censored, f"nd_{nd_policy}", "measured")
    return result


def _complete_matrix(rows: pd.DataFrame, reference: list[str], sample_ids: list[str] | None = None) -> pd.DataFrame:
    """Return an explicitly complete matrix or reject unmeasured combinations."""
    if sample_ids is None:
        sample_ids = rows["sample_id"].drop_duplicates().tolist()
    matrix = rows.pivot(index="sample_id", columns="compound", values="nmol_p_l")
    matrix = matrix.reindex(index=sample_ids, columns=reference)
    if matrix.isna().any().any():
        missing_positions = np.argwhere(matrix.isna().to_numpy())
        examples = [f"{matrix.index[i]}×{matrix.columns[j]}" for i, j in missing_positions[:6]]
        raise ValidationError(
            "reference measurements are missing: " + ", ".join(examples)
            + ". An absent row is not a nondetection and is never replaced by zero"
        )
    return matrix


def panel_coverage(
    phosphorus_rows: pd.DataFrame,
    panel: Iterable[str],
    reference: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Compute each sample's panel P / measured reference-target P.

    Every reference compound must have a record in every evaluated sample.
    Reference defaults to all compounds in the supplied table. A zero reference
    sum yields NaN coverage and status='zero_reference_p', not zero coverage.
    """
    rows = validate_phosphorus_rows(phosphorus_rows)
    reference_names = compound_list(
        rows["compound"].drop_duplicates().tolist() if reference is None else reference,
        "reference",
    )
    panel_names = compound_list(panel, "panel")
    unknown = set(panel_names) - set(reference_names)
    if unknown:
        raise ValidationError(f"panel is not a subset of reference: {', '.join(sorted(unknown))}")
    matrix = _complete_matrix(rows, reference_names)
    denominator = matrix.sum(axis=1)
    numerator = matrix[panel_names].sum(axis=1)
    if not np.isfinite(denominator.to_numpy()).all():
        raise ValidationError("reference concentration sum overflowed")
    result = pd.DataFrame({
        "sample_id": matrix.index,
        "panel_p_nmol_l": numerator.to_numpy(),
        "reference_p_nmol_l": denominator.to_numpy(),
        "coverage_fraction": np.divide(
            numerator.to_numpy(), denominator.to_numpy(),
            out=np.full(len(matrix), np.nan), where=denominator.to_numpy() > 0,
        ),
        "panel_compound_count": len(panel_names),
        "reference_compound_count": len(reference_names),
        "status": np.where(denominator.to_numpy() > 0, "ok", "zero_reference_p"),
    })
    return result.reset_index(drop=True)


def summarize_coverage(coverage: pd.DataFrame) -> dict:
    """Summarize sample-mean coverage separately from a ratio of summed concentrations.

    The pooled ratio weights samples by measured target P concentration. It is
    not a hydrological load, a total phosphorus inventory, or a flow-weighted
    removal estimate. Zero-reference samples are excluded only from the mean
    of individual fractions, and their number is reported explicitly.
    """
    require_columns(coverage, ["sample_id", "panel_p_nmol_l", "reference_p_nmol_l"], "coverage")
    if coverage.empty:
        raise ValidationError("coverage cannot be empty")
    ids = identifier_column(coverage["sample_id"], "sample_id")
    if ids.duplicated().any():
        raise ValidationError("coverage must contain one row per sample_id")
    numerator = numeric_column(coverage["panel_p_nmol_l"], "panel_p_nmol_l", minimum=0)
    denominator = numeric_column(coverage["reference_p_nmol_l"], "reference_p_nmol_l", minimum=0)
    if numerator.gt(denominator + np.maximum(1.0, denominator) * 1e-12).any():
        raise ValidationError("panel phosphorus exceeds its reference phosphorus")
    nonzero = denominator.gt(0)
    numerator_sum = float(numerator.sum())
    denominator_sum = float(denominator.sum())
    if not np.isfinite([numerator_sum, denominator_sum]).all():
        raise ValidationError("coverage concentration sum overflowed")
    return {
        "samples_total": int(len(coverage)),
        "samples_with_nonzero_reference": int(nonzero.sum()),
        "samples_with_zero_reference": int((~nonzero).sum()),
        "mean_sample_coverage_fraction": float((numerator[nonzero] / denominator[nonzero]).mean()) if nonzero.any() else None,
        "pooled_coverage_fraction": numerator_sum / denominator_sum if denominator_sum > 0 else None,
        "sum_panel_p_nmol_l": numerator_sum,
        "sum_reference_p_nmol_l": denominator_sum,
    }
