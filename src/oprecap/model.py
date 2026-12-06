"""Fit and reuse JSON-serializable models of measured biological responses."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .prediction import _numeric_frame


SCHEMA = "oprecap-response-model"
SCHEMA_VERSION = 1
FEATURE_MODES = {
    "background", "total_p", "molecules",
    "total_p_and_detection", "molecules_and_detection",
}
FEATURE_TRANSFORMS = {"none", "log1p", "log10p1"}
RESPONSE_TRANSFORMS = {"none", "log1p", "log10", "log10p1"}


def _frame(frame, name, *, nonnegative=False):
    result = _numeric_frame(frame, name, nonnegative=nonnegative)
    result.index = result.index.astype(str)
    result.columns = result.columns.astype(str)
    if not result.index.is_unique:
        raise ValueError(f"{name} sample IDs collide after conversion to text")
    return result


def _aligned(frame, ids, name, columns=None):
    result = _frame(frame, name)
    if set(result.index) != set(ids):
        raise ValueError(f"{name} and chemistry must have exactly the same sample IDs")
    result = result.loc[ids]
    if columns is not None:
        missing = sorted(set(columns) - set(result.columns))
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")
        result = result.loc[:, columns]
    return result


def _transform(values, transform):
    if transform == "none":
        return values
    if transform == "log10":
        if (values <= 0).any():
            raise ValueError("log10 response transformation requires strictly positive responses")
        return np.log10(values)
    if (values < 0).any():
        raise ValueError(f"{transform} transformation requires nonnegative values")
    return np.log1p(values) if transform == "log1p" else np.log10(1.0 + values)


def _inverse_response(values, transform):
    with np.errstate(over="ignore", invalid="ignore"):
        if transform == "none":
            result = values
        elif transform == "log1p":
            result = np.expm1(values)
        elif transform == "log10":
            result = np.power(10.0, values)
        else:
            result = np.power(10.0, values) - 1.0
    if not np.isfinite(result).all():
        raise ValueError("Inverse response transformation overflowed for the supplied samples")
    return result


def _features(p, background, detections, mode, transform, background_columns=None):
    """Build the same ordered feature matrix for fitting and prediction."""
    if background_columns is None:
        background_columns = [] if background is None else list(_frame(background, "background").columns)
    if background_columns:
        if background is None:
            raise ValueError("background measurements required by the model are missing")
        b = _aligned(background, p.index, "background", background_columns)
        arrays = [b.to_numpy()]
        names = [f"background:{column}" for column in background_columns]
    else:
        arrays = [np.ones((len(p), 1))]
        names = ["intercept_only"]
    if mode.startswith("total_p"):
        total = p.to_numpy().sum(axis=1, keepdims=True)
        if not np.isfinite(total).all():
            raise ValueError("Summed phosphorus overflowed; check input units")
        arrays.append(_transform(total, transform))
        names.append("total_p:nmol_P_L")
    elif mode.startswith("molecules"):
        arrays.append(_transform(p.to_numpy(), transform))
        names.extend(f"molecule:{column}" for column in p.columns)
    if mode.endswith("_and_detection"):
        if detections is None:
            raise ValueError("detection flags required by the model are missing")
        flags = _aligned(detections, p.index, "detections", list(p.columns)).to_numpy()
        if not np.isin(flags, [0, 1]).all():
            raise ValueError("detection flags must be 0 or 1")
        arrays.append(flags)
        names.extend(f"detected:{column}" for column in p.columns)
    return np.column_stack(arrays), names, background_columns


def fit_response_model(
    p_nm: pd.DataFrame,
    responses: pd.DataFrame,
    groups: pd.Series,
    *,
    background: pd.DataFrame | None = None,
    detections: pd.DataFrame | None = None,
    feature_mode: str = "molecules",
    feature_transform: str = "log1p",
    response_transform: str = "none",
    alphas: Iterable[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> dict:
    """Tune ridge regression within labelled training groups, then fit all training rows.

    ``p_nm`` contains nmol P/L by compound. DataFrame indexes are sample IDs;
    ``responses`` has one column per biological endpoint. The returned dictionary
    can be saved with ``json.dump`` and used without pickle or training data.
    ``log1p`` is the natural logarithm; ``log10p1`` means log10(1+x).
    """
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"feature_mode must be one of {sorted(FEATURE_MODES)}")
    if feature_transform not in FEATURE_TRANSFORMS:
        raise ValueError(f"feature_transform must be one of {sorted(FEATURE_TRANSFORMS)}")
    if response_transform not in RESPONSE_TRANSFORMS:
        raise ValueError(f"response_transform must be one of {sorted(RESPONSE_TRANSFORMS)}")
    p = _frame(p_nm, "p_nm", nonnegative=True).sort_index()
    y = _aligned(responses, p.index, "responses")
    if not isinstance(groups, pd.Series) or not groups.index.is_unique or groups.isna().any():
        raise ValueError("groups must be a complete Series with unique sample IDs")
    g = groups.copy()
    g.index = g.index.astype(str)
    if not g.index.is_unique or set(g.index) != set(p.index):
        raise ValueError("groups and chemistry must have exactly the same sample IDs")
    g = g.loc[p.index]
    if len(g.map(lambda value: (type(value).__name__, str(value))).unique()) != len(g.astype(str).unique()):
        raise ValueError("Group labels collide after conversion to text")
    g = g.astype(str)
    if any(not value.strip() for value in g):
        raise ValueError("Group labels cannot be blank")
    if g.nunique() < 2:
        raise ValueError("At least two groups are needed for group-based tuning")
    penalties = np.asarray(list(alphas), dtype=float)
    if penalties.ndim != 1 or not len(penalties) or not np.isfinite(penalties).all() or (penalties <= 0).any():
        raise ValueError("alphas must contain positive finite numbers")
    x, feature_names, bg_columns = _features(p, background, detections, feature_mode, feature_transform)
    transformed = _transform(y.to_numpy(), response_transform)
    models = []
    for endpoint_index, endpoint in enumerate(y.columns):
        search = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": penalties.tolist()},
            cv=GroupKFold(n_splits=min(5, g.nunique())),
            scoring="neg_mean_absolute_error", n_jobs=1, error_score="raise",
        )
        search.fit(x, transformed[:, endpoint_index], groups=g.to_numpy())
        scaler = search.best_estimator_.named_steps["standardscaler"]
        ridge = search.best_estimator_.named_steps["ridge"]
        models.append({
            "endpoint": endpoint,
            "alpha": float(search.best_params_["ridge__alpha"]),
            "inner_cv_mae": float(-search.best_score_),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coefficients": ridge.coef_.tolist(),
            "intercept": float(ridge.intercept_),
        })
    return {
        "schema": SCHEMA, "schema_version": SCHEMA_VERSION,
        "model_type": "standardized_ridge", "concentration_unit": "nmol P/L",
        "compound_columns": list(p.columns), "background_columns": bg_columns,
        "feature_mode": feature_mode, "feature_transform": feature_transform,
        "response_transform": response_transform, "feature_names": feature_names,
        "endpoint_models": models, "alphas": penalties.tolist(),
        "training_sample_ids": p.index.tolist(), "training_groups": sorted(g.unique().tolist()),
        "training_group_labels": g.tolist(), "training_n_samples": len(p),
        "tuning": "group-k-fold MAE; feature scaling fitted within each training fold",
    }


def _model_names(value, name, *, allow_empty=False):
    if (not isinstance(value, list) or (not value and not allow_empty)
            or any(not isinstance(item, str) or not item.strip() for item in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"Model {name} must be a list of unique nonblank strings")
    return value


def _vector(value, length, name):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid model {name}") from exc
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"Model {name} must contain {length} finite numbers")
    return result


def predict_response_model(
    p_nm: pd.DataFrame,
    model: dict,
    *,
    background: pd.DataFrame | None = None,
    detections: pd.DataFrame | None = None,
    budget: int | None = None,
) -> pd.DataFrame:
    """Predict new sample responses and rank separately for each endpoint.

    No response column or group label is needed. Higher predicted response gets
    higher priority; tied scores are ordered by sample ID. ``budget`` marks the
    first K samples per endpoint as selected; when omitted, selected is False.
    Additional input compound/background columns are ignored.
    """
    if (not isinstance(model, dict) or model.get("schema") != SCHEMA
            or type(model.get("schema_version")) is not int
            or model["schema_version"] != SCHEMA_VERSION):
        raise ValueError("Unsupported response model schema or schema_version")
    if model.get("model_type") != "standardized_ridge" or model.get("concentration_unit") != "nmol P/L":
        raise ValueError("Response model must specify standardized_ridge and nmol P/L")
    compounds = _model_names(model.get("compound_columns"), "compound_columns")
    bg_columns = _model_names(model.get("background_columns"), "background_columns", allow_empty=True)
    feature_names = _model_names(model.get("feature_names"), "feature_names")
    mode, transform = model.get("feature_mode"), model.get("feature_transform")
    response_transform = model.get("response_transform")
    if not isinstance(mode, str) or mode not in FEATURE_MODES:
        raise ValueError("Unsupported model feature_mode")
    if not isinstance(transform, str) or transform not in FEATURE_TRANSFORMS:
        raise ValueError("Unsupported model feature_transform")
    if not isinstance(response_transform, str) or response_transform not in RESPONSE_TRANSFORMS:
        raise ValueError("Unsupported model response_transform")
    p = _frame(p_nm, "p_nm", nonnegative=True).sort_index()
    missing = sorted(set(compounds) - set(p.columns))
    if missing:
        raise ValueError(f"p_nm is missing model compounds: {missing}")
    p = p.loc[:, compounds]
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or not 1 <= budget <= len(p)):
        raise ValueError("budget must be an integer between 1 and the number of samples")
    x, names, _ = _features(p, background, detections, mode, transform, bg_columns)
    if names != feature_names:
        raise ValueError("Model feature_names do not match the recorded feature construction")
    endpoint_models = model.get("endpoint_models")
    if not isinstance(endpoint_models, list) or not endpoint_models or not all(isinstance(item, dict) for item in endpoint_models):
        raise ValueError("Model endpoint_models must be a nonempty list of endpoint models")
    _model_names([item.get("endpoint") for item in endpoint_models], "endpoints")
    rows = []
    for item in endpoint_models:
        mean = _vector(item.get("scaler_mean"), x.shape[1], "scaler_mean")
        scale = _vector(item.get("scaler_scale"), x.shape[1], "scaler_scale")
        coefficients = _vector(item.get("coefficients"), x.shape[1], "coefficients")
        if (scale <= 0).any():
            raise ValueError("Model scaler_scale must be positive")
        intercept = _vector([item.get("intercept")], 1, "intercept")[0]
        alpha = _vector([item.get("alpha")], 1, "alpha")[0]
        if alpha <= 0:
            raise ValueError("Model alpha must be positive")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            predicted = ((x - mean) / scale) @ coefficients + intercept
        if not np.isfinite(predicted).all():
            raise ValueError("Model predictions are nonfinite for the supplied samples")
        original = _inverse_response(predicted, response_transform)
        ranked = np.argsort(-predicted, kind="stable")
        for rank, index in enumerate(ranked, start=1):
            rows.append({
                "sample_id": p.index[index], "endpoint": item["endpoint"],
                "predicted_model_scale": float(predicted[index]),
                "predicted_response": float(original[index]),
                "priority_rank": rank, "selected": budget is not None and rank <= budget,
            })
    return pd.DataFrame(rows)
