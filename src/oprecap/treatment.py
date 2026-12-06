"""Audit treatment conclusions against changes in molecular coverage.

All declines here are relative differences in supplied water-phase
concentrations, R = 1 - C_effluent / C_influent. They are not plant-wide removal
loads or evidence that a measured product arose from the paired parent. Flow,
phase transfer, residence time, and unmeasured phosphorus need separate data.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .phosphorus import _complete_matrix
from .validation import (
    ValidationError, compound_list, validate_pairs, validate_phosphorus_rows,
)


def _decline(influent: float, effluent: float) -> float:
    if influent <= 0:
        return float("nan")
    result = 1.0 - effluent / influent
    if not np.isfinite(result):
        raise ValidationError("concentration ratio overflowed. Check units and near-zero inlet values")
    return result


def _direction_reversal(first: float, second: float) -> bool | None:
    if not np.isfinite([first, second]).all():
        return None
    return bool(first * second < 0)


def _pair_inputs(rows: pd.DataFrame, pairs: pd.DataFrame, reference: list[str]):
    clean = validate_phosphorus_rows(rows)
    pairing = validate_pairs(pairs)
    sample_ids = pd.concat([
        pairing["influent_sample_id"], pairing["effluent_sample_id"]
    ]).drop_duplicates().tolist()
    matrix = _complete_matrix(clean, reference, sample_ids)
    return pairing, matrix


def pair_treatment(
    phosphorus_rows: pd.DataFrame,
    pairs: pd.DataFrame,
    parent: str,
    product: str,
) -> pd.DataFrame:
    """Compare parent-only and parent+product water-phase concentration declines.

    pairs requires comparison_id, influent_sample_id, effluent_sample_id. For
    positive parent and product inlet concentrations, the exact identity is

        R_parent - R_pair = w_product,in * (R_parent - R_product).

    It shows that a product's inlet phosphorus share and its decline relative
    to the parent's jointly determine omission bias. Molecular labels reflect
    the user's supplied pairing, not an inferred transformation pathway.
    Undefined declines or weights are NaN with an explicit status.
    """
    names = compound_list([parent, product], "parent/product pair")
    parent, product = names
    pairing, matrix = _pair_inputs(phosphorus_rows, pairs, names)
    output = []
    for pair in pairing.itertuples(index=False):
        inlet = matrix.loc[pair.influent_sample_id]
        outlet = matrix.loc[pair.effluent_sample_id]
        p0, d0 = float(inlet[parent]), float(inlet[product])
        p1, d1 = float(outlet[parent]), float(outlet[product])
        total0, total1 = p0 + d0, p1 + d1
        if not np.isfinite([total0, total1]).all():
            raise ValidationError("parent+product concentration sum overflowed")
        rp, rd, rt = _decline(p0, p1), _decline(d0, d1), _decline(total0, total1)
        weight = d0 / total0 if total0 > 0 else float("nan")
        bias = rp - rt
        identity = weight * (rp - rd) if p0 > 0 and d0 > 0 else float("nan")
        flags = []
        if p0 == 0:
            flags.append("zero_parent_influent")
        if d0 == 0:
            flags.append("zero_product_influent")
        if total0 == 0:
            flags.append("zero_pair_influent")
        output.append({
            "comparison_id": pair.comparison_id,
            "influent_sample_id": pair.influent_sample_id,
            "effluent_sample_id": pair.effluent_sample_id,
            "parent": parent,
            "product": product,
            "parent_influent_nmol_p_l": p0,
            "parent_effluent_nmol_p_l": p1,
            "product_influent_nmol_p_l": d0,
            "product_effluent_nmol_p_l": d1,
            "pair_influent_nmol_p_l": total0,
            "pair_effluent_nmol_p_l": total1,
            "parent_net_change_nmol_p_l": p1 - p0,
            "product_net_change_nmol_p_l": d1 - d0,
            "pair_net_change_nmol_p_l": total1 - total0,
            "parent_decline_fraction": rp,
            "product_decline_fraction": rd,
            "pair_decline_fraction": rt,
            "product_influent_p_fraction": weight,
            "omission_bias_fraction": bias,
            "omission_bias_percentage_points": 100.0 * bias,
            "identity_bias_fraction": identity,
            "identity_residual": bias - identity,
            "direction_reversal": _direction_reversal(rp, rt),
            "status": "|".join(flags) if flags else "ok",
        })
    return pd.DataFrame(output)


def omission_analysis(
    phosphorus_rows: pd.DataFrame,
    pairs: pd.DataFrame,
    reference: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Measure each compound's leave-one-compound-out influence on a decline.

    For each supplied comparison and reference compound j, omit only j and
    compare the remaining panel's decline with the full measured reference:

        bias_j = R_without_j - R_full
               = w_j,in * (R_without_j - R_j).

    Positive bias overstates the reference concentration decline. Absolute
    bias gives a retrospective influence ranking within that comparison. This
    is not a jointly optimized panel and does not estimate unmeasured species.
    A missing compound record is rejected, even when its concentration might
    plausibly be low. Zero denominator cases remain explicitly undefined.
    """
    clean = validate_phosphorus_rows(phosphorus_rows)
    names = compound_list(
        clean["compound"].drop_duplicates().tolist() if reference is None else reference,
        "reference",
    )
    if len(names) < 2:
        raise ValidationError("omission analysis requires at least two reference compounds")
    pairing, matrix = _pair_inputs(clean, pairs, names)
    output = []
    for pair in pairing.itertuples(index=False):
        inlet = matrix.loc[pair.influent_sample_id].to_numpy(dtype=float)
        outlet = matrix.loc[pair.effluent_sample_id].to_numpy(dtype=float)
        total0, total1 = float(inlet.sum()), float(outlet.sum())
        if not np.isfinite([total0, total1]).all():
            raise ValidationError("reference concentration sum overflowed")
        full_decline = _decline(total0, total1)
        for index, compound in enumerate(names):
            retained = np.arange(len(names)) != index
            retained0, retained1 = float(inlet[retained].sum()), float(outlet[retained].sum())
            c0, c1 = float(inlet[index]), float(outlet[index])
            retained_decline = _decline(retained0, retained1)
            omitted_decline = _decline(c0, c1)
            share = c0 / total0 if total0 > 0 else float("nan")
            bias = retained_decline - full_decline
            identity = share * (retained_decline - omitted_decline) if c0 > 0 and retained0 > 0 else float("nan")
            flags = []
            if total0 == 0:
                flags.append("zero_reference_influent")
            if retained0 == 0:
                flags.append("zero_retained_influent")
            if c0 == 0:
                flags.append("zero_omitted_influent")
            output.append({
                "comparison_id": pair.comparison_id,
                "influent_sample_id": pair.influent_sample_id,
                "effluent_sample_id": pair.effluent_sample_id,
                "omitted_compound": compound,
                "omitted_influent_nmol_p_l": c0,
                "omitted_effluent_nmol_p_l": c1,
                "reference_influent_nmol_p_l": total0,
                "reference_effluent_nmol_p_l": total1,
                "retained_influent_nmol_p_l": retained0,
                "retained_effluent_nmol_p_l": retained1,
                "omitted_influent_p_fraction": share,
                "omitted_decline_fraction": omitted_decline,
                "reference_decline_fraction": full_decline,
                "retained_decline_fraction": retained_decline,
                "omission_bias_fraction": bias,
                "omission_bias_percentage_points": bias * 100.0,
                "absolute_bias_percentage_points": abs(bias) * 100.0,
                "identity_bias_fraction": identity,
                "identity_residual": bias - identity,
                "direction_reversal": _direction_reversal(retained_decline, full_decline),
                "status": "|".join(flags) if flags else "ok",
            })
    result = pd.DataFrame(output)
    result["influence_rank"] = result.groupby("comparison_id")["absolute_bias_percentage_points"].rank(
        method="min", ascending=False, na_option="keep"
    )
    return result
