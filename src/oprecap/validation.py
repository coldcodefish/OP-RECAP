"""Input validation shared by OP-RECAP's reusable accounting functions.

The functions return copies and never fill missing measurements with zero.
Column names are intentionally explicit so that CSV data can be audited before
an analysis is run. Identifiers are stripped strings. Replicate measurements
must have distinct sample IDs or be aggregated explicitly by the researcher.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


class ValidationError(ValueError):
    """The supplied data do not meet the documented scientific input schema."""


def require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    """Raise a readable error if required columns are absent."""
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(f"{label} must be a pandas DataFrame")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValidationError(f"{label} is missing columns: {', '.join(missing)}")
    if frame.columns.duplicated().any():
        raise ValidationError(f"{label} contains duplicate column names")


def identifier_column(series: pd.Series, name: str) -> pd.Series:
    """Normalize nonempty IDs without inventing values for missing IDs."""
    if series.isna().any():
        raise ValidationError(f"{name} contains missing identifiers")
    result = series.astype(str).str.strip()
    if result.eq("").any():
        raise ValidationError(f"{name} contains empty identifiers")
    return result


def numeric_column(
    series: pd.Series,
    name: str,
    *,
    allow_missing: bool = False,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> pd.Series:
    """Parse numeric data and reject infinities or unintended missing values."""
    if pd.api.types.is_bool_dtype(series) or series.dropna().map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValidationError(f"{name} must contain numbers, not booleans")
    try:
        result = pd.to_numeric(series, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise ValidationError(
            f"{name} must contain numeric values or explicitly allowed empty cells"
        ) from exc
    if not allow_missing and result.isna().any():
        raise ValidationError(f"{name} contains missing values")
    present = result.dropna()
    if not np.isfinite(present.to_numpy()).all():
        raise ValidationError(f"{name} contains infinite values")
    if strictly_positive and present.le(0).any():
        raise ValidationError(f"{name} must be strictly positive")
    if minimum is not None and present.lt(minimum).any():
        raise ValidationError(f"{name} must be at least {minimum}")
    return result


def boolean_column(series: pd.Series, name: str) -> pd.Series:
    """Accept only explicit true/false or 1/0 representations."""
    if series.isna().any():
        raise ValidationError(f"{name} contains missing flags")
    mapping = {"true": True, "false": False, "1": True, "0": False,
               "1.0": True, "0.0": False}
    normalized = series.astype(str).str.strip().str.lower()
    invalid = ~normalized.isin(mapping)
    if invalid.any():
        examples = ", ".join(normalized[invalid].unique()[:5])
        raise ValidationError(f"{name} must contain true/false or 1/0, got {examples}")
    return normalized.map(mapping).astype(bool)


def compound_list(values: Iterable[str], label: str) -> list[str]:
    """Validate a nonempty ordered set of compound identifiers."""
    if isinstance(values, str):
        raise ValidationError(f"{label} must be a list, not a single string")
    raw = list(values)
    if not raw:
        raise ValidationError(f"{label} cannot be empty")
    result = identifier_column(pd.Series(raw), label).tolist()
    if len(result) != len(set(result)):
        raise ValidationError(f"{label} contains duplicate compounds")
    return result


def validate_compounds(compounds: pd.DataFrame) -> pd.DataFrame:
    """Validate metadata: compound, molecular_weight_g_mol, and integer n_p."""
    require_columns(compounds, ["compound", "molecular_weight_g_mol", "n_p"], "compounds")
    if compounds.empty:
        raise ValidationError("compounds cannot be empty")
    result = compounds.copy()
    result["compound"] = identifier_column(result["compound"], "compound")
    if result["compound"].duplicated().any():
        raise ValidationError("compounds contains duplicate compound identifiers")
    result["molecular_weight_g_mol"] = numeric_column(
        result["molecular_weight_g_mol"], "molecular_weight_g_mol", strictly_positive=True
    )
    n_p = numeric_column(result["n_p"], "n_p", strictly_positive=True)
    if not np.equal(n_p, np.floor(n_p)).all():
        raise ValidationError("n_p must be a strictly positive integer for each compound")
    if n_p.ge(2**63).any():
        raise ValidationError("n_p is outside the supported integer range")
    result["n_p"] = n_p.astype(np.int64)
    return result


def validate_phosphorus_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Validate unique sample×compound observations expressed in nmol P/L."""
    require_columns(rows, ["sample_id", "compound", "nmol_p_l"], "phosphorus rows")
    if rows.empty:
        raise ValidationError("phosphorus rows cannot be empty")
    result = rows.copy()
    result["sample_id"] = identifier_column(result["sample_id"], "sample_id")
    result["compound"] = identifier_column(result["compound"], "compound")
    if result.duplicated(["sample_id", "compound"]).any():
        raise ValidationError(
            "duplicate sample_id×compound records: aggregate replicates explicitly first"
        )
    result["nmol_p_l"] = numeric_column(result["nmol_p_l"], "nmol_p_l", minimum=0)
    return result


def validate_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Validate explicit influent/effluent pairing without inferring pairings."""
    columns = ["comparison_id", "influent_sample_id", "effluent_sample_id"]
    require_columns(pairs, columns, "pairs")
    if pairs.empty:
        raise ValidationError("pairs cannot be empty")
    result = pairs.copy()
    for column in columns:
        result[column] = identifier_column(result[column], column)
    if result["comparison_id"].duplicated().any():
        raise ValidationError("comparison_id must be unique")
    if result["influent_sample_id"].eq(result["effluent_sample_id"]).any():
        raise ValidationError("influent and effluent sample IDs must differ within each pair")
    return result
