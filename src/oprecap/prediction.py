"""Evaluate molecular information on user-provided, group-labelled water samples.

This reusable implementation is distinct from the byte-preserved manuscript
model scripts. Every outer prediction leaves an entire group out. Ridge tuning
and feature scaling use only outer-training samples. Optional bootstrap
intervals resample groups of fixed held-out losses and are exploratory,
pointwise intervals, not the manuscript's 69-endpoint simultaneous intervals.
"""
from __future__ import annotations

import json
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _numeric_frame(frame: pd.DataFrame, name: str, nonnegative: bool = False) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a nonempty DataFrame")
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"{name} needs unique, nonmissing sample IDs")
    if (not frame.columns.is_unique or frame.columns.hasnans
            or any(not str(x).strip() for x in frame.columns)):
        raise ValueError(f"{name} has duplicate, blank or missing columns")
    if len({str(x) for x in frame.columns}) != len(frame.columns):
        raise ValueError(f"{name} column names collide after conversion to text")
    if any(not str(x).strip() for x in frame.index):
        raise ValueError(f"{name} contains blank sample IDs")
    result = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError(f"{name} contains missing or nonfinite measurements")
    if nonnegative and (result.to_numpy() < 0).any():
        raise ValueError(f"{name} must be nonnegative")
    return result


def compare_information(
    p_nm: pd.DataFrame,
    responses: pd.DataFrame,
    groups: pd.Series,
    *,
    background: pd.DataFrame | None = None,
    detections: pd.DataFrame | None = None,
    feature_transform: str = "log1p",
    response_transform: str = "none",
    alphas: Iterable[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
    budget: int = 8,
    positive_threshold: float | None = None,
    bootstrap_repeats: int = 1000,
    seed: int = 20261122,
) -> dict:
    """Compare background, summed phosphorus and molecularly resolved inputs.

    All frames use the same unique sample IDs. ``p_nm`` is nmol P/L by compound.
    ``groups`` should identify the geographic/campaign units to be held out.
    ``positive_threshold`` is a user-specified cutoff in *original* response
    units. If absent, no biological positive/negative status is invented.

    For each endpoint, outputs contain pooled out-of-group MAE, per-sample
    predictions, selected sample IDs, inner-selected ridge penalties, and
    paired loss-difference bootstrap intervals. The top-budget selection is a
    retrospective use of held-out predictions. It is not a new field trial.
    """
    p = _numeric_frame(p_nm, "p_nm", nonnegative=True)
    p.index = p.index.astype(str)
    if not p.index.is_unique:
        raise ValueError("sample IDs collide after conversion to text")
    p = p.sort_index()
    y_frame = _numeric_frame(responses, "responses")
    y_frame.index = y_frame.index.astype(str)
    if not y_frame.index.is_unique or set(y_frame.index) != set(p.index):
        raise ValueError("responses and chemistry must have exactly the same sample IDs")
    y_frame = y_frame.loc[p.index]
    if not isinstance(groups, pd.Series) or groups.isna().any() or not groups.index.is_unique:
        raise ValueError("groups must be a complete Series with unique sample IDs")
    groups = groups.copy()
    groups.index = groups.index.astype(str)
    if not groups.index.is_unique or set(groups.index) != set(p.index):
        raise ValueError("groups and chemistry must have exactly the same sample IDs")
    aligned_groups = groups.loc[p.index]
    if len(aligned_groups.map(lambda x: (type(x).__name__, str(x))).unique()) != len(aligned_groups.astype(str).unique()):
        raise ValueError("Group labels collide after conversion to text")
    group_values = aligned_groups.astype(str).to_numpy()
    if any(not x.strip() for x in group_values):
        raise ValueError("group labels cannot be blank")
    unique_groups = np.unique(group_values)
    if len(unique_groups) < 3:
        raise ValueError("At least three groups are needed for outer holdout plus inner group tuning")
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or not 1 <= budget <= len(p):
        raise ValueError("budget must be an integer between 1 and the number of samples")
    if isinstance(bootstrap_repeats, bool) or not isinstance(bootstrap_repeats, (int, np.integer)) or bootstrap_repeats < 0:
        raise ValueError("bootstrap_repeats must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if positive_threshold is not None and not np.isfinite(positive_threshold):
        raise ValueError("positive_threshold must be finite")
    if feature_transform not in {"none", "log1p", "log10p1"} or response_transform not in {"none", "log1p", "log10p1", "log10"}:
        raise ValueError("Unsupported feature or response transformation")
    if response_transform in {"log1p", "log10p1"} and (y_frame.to_numpy() < 0).any():
        raise ValueError("log1p/log10p1 response transformation requires nonnegative responses")
    if response_transform == "log10" and (y_frame.to_numpy() <= 0).any():
        raise ValueError("log10 response transformation requires strictly positive responses")
    alpha_values = np.asarray(list(alphas), dtype=float)
    if alpha_values.ndim != 1 or len(alpha_values) == 0 or not np.isfinite(alpha_values).all() or (alpha_values <= 0).any():
        raise ValueError("alphas must contain positive finite numbers")

    if background is None:
        bg = np.ones((len(p), 1), dtype=float)
        bg_names = ["intercept_only"]
    else:
        b = _numeric_frame(background, "background")
        b.index = b.index.astype(str)
        if not b.index.is_unique or set(b.index) != set(p.index):
            raise ValueError("background and chemistry must have exactly the same sample IDs")
        bg = b.loc[p.index].to_numpy()
        bg_names = [str(c) for c in b.columns]
    raw = p.to_numpy()
    summed = raw.sum(axis=1, keepdims=True)
    if not np.isfinite(summed).all():
        raise ValueError("Summed phosphorus overflowed. Check concentration units")
    transform = {"none": lambda x: x, "log1p": np.log1p, "log10p1": lambda x: np.log1p(x) / np.log(10.)}
    molecular = transform[feature_transform](raw)
    total = transform[feature_transform](summed)
    features = {
        "background": bg,
        "background_plus_total_p": np.column_stack((bg, total)),
        "background_plus_molecules": np.column_stack((bg, molecular)),
    }
    if detections is not None:
        d = _numeric_frame(detections, "detections")
        d.index = d.index.astype(str)
        if (not d.index.is_unique or set(d.index) != set(p.index)
                or set(d.columns) != set(p.columns)):
            raise ValueError("detection flags must have the same sample IDs and compound columns")
        flags = d.loc[p.index, p.columns].to_numpy()
        if not np.isin(flags, [0, 1]).all():
            raise ValueError("detection flags must be 0 or 1")
        features["background_plus_total_p_and_detection"] = np.column_stack((bg, total, flags))
        features["background_plus_molecules_and_detection"] = np.column_stack((bg, molecular, flags))

    split_indices = list(LeaveOneGroupOut().split(raw, groups=group_values))
    predictions, tuning, fold_rows, metrics, selections = [], [], [], [], []
    rng = np.random.default_rng(seed)
    group_indices = [np.flatnonzero(group_values == g) for g in unique_groups]
    # Resample groups with replacement. The same resamples compare all methods.
    bootstrap_draws = [
        np.concatenate([group_indices[i] for i in rng.integers(len(group_indices), size=len(group_indices))])
        for _ in range(bootstrap_repeats)
    ]
    for endpoint in y_frame.columns:
        raw_y = y_frame[endpoint].to_numpy()
        y = np.log10(raw_y) if response_transform == "log10" else transform[response_transform](raw_y)
        pred_by_model = {}
        for model_name, x in features.items():
            predicted = np.full(len(p), np.nan)
            for fold_id, (train, test) in enumerate(split_indices, start=1):
                n_inner = min(5, len(np.unique(group_values[train])))
                search = GridSearchCV(
                    make_pipeline(StandardScaler(), Ridge()),
                    {"ridge__alpha": alpha_values.tolist()},
                    scoring="neg_mean_absolute_error",
                    cv=GroupKFold(n_splits=n_inner),
                    n_jobs=1,
                    error_score="raise",
                )
                search.fit(x[train], y[train], groups=group_values[train])
                predicted[test] = search.predict(x[test])
                tuning.append({
                    "endpoint": endpoint, "model": model_name, "fold": fold_id,
                    "held_out_group": str(group_values[test[0]]),
                    "n_train": len(train), "n_test": len(test),
                    "alpha": search.best_params_["ridge__alpha"],
                    "inner_mae": -search.best_score_,
                    "train_groups": json.dumps(np.unique(group_values[train]).tolist()),
                })
                if model_name == "background":
                    for i in test:
                        fold_rows.append({"endpoint": endpoint, "sample_id": p.index[i],
                                          "group": group_values[i], "outer_fold": fold_id})
            if not np.isfinite(predicted).all():
                raise RuntimeError("Not all samples obtained a finite held-out prediction")
            pred_by_model[model_name] = predicted

        base_loss = np.abs(y - pred_by_model["background"])
        base_mae = float(base_loss.mean())
        for model_name, predicted in pred_by_model.items():
            loss = np.abs(y - predicted)
            paired_gain = base_loss - loss
            draws = np.array([paired_gain[ids].mean() for ids in bootstrap_draws])
            lower, upper = (np.quantile(draws, [0.025, 0.975]).tolist()
                            if len(draws) else [float("nan"), float("nan")])
            # Stable sample-ID tie handling after initial sample-ID sort.
            ranked = np.argsort(-predicted, kind="stable")[:budget]
            positive = None if positive_threshold is None else raw_y >= positive_threshold
            cutoff = predicted[ranked[-1]]
            cutoff_tie = bool((predicted == cutoff).sum() > (predicted[ranked] == cutoff).sum())
            metrics.append({
                "endpoint": endpoint, "model": model_name, "n_samples": len(p),
                "n_groups": len(unique_groups), "mae": float(loss.mean()),
                "mae_scale": response_transform,
                "mae_gain_vs_background": float(paired_gain.mean()),
                "relative_mae_improvement_pct": 100 * float(paired_gain.mean()) / base_mae if base_mae else np.nan,
                "pointwise_bootstrap_lower": lower, "pointwise_bootstrap_upper": upper,
                "budget": budget,
                "hits": int(positive[ranked].sum()) if positive is not None else np.nan,
                "positive_count": int(positive.sum()) if positive is not None else np.nan,
                "precision_at_budget": float(positive[ranked].mean()) if positive is not None else np.nan,
                "tie_at_cutoff": cutoff_tie,
            })
            for i, sample_id in enumerate(p.index):
                predictions.append({"sample_id": sample_id, "group": group_values[i],
                                    "endpoint": endpoint, "model": model_name,
                                    "observed_raw": raw_y[i], "observed_model_scale": y[i],
                                    "predicted_model_scale": predicted[i],
                                    "absolute_error": loss[i]})
            for rank, i in enumerate(ranked, start=1):
                selections.append({"endpoint": endpoint, "model": model_name, "rank": rank,
                                   "sample_id": p.index[i], "group": group_values[i],
                                   "predicted_model_scale": predicted[i], "observed_raw": raw_y[i],
                                   "is_positive": bool(positive[i]) if positive is not None else None})

    return {
        "metrics": pd.DataFrame(metrics), "predictions": pd.DataFrame(predictions),
        "selections": pd.DataFrame(selections), "tuning": pd.DataFrame(tuning),
        "folds": pd.DataFrame(fold_rows),
        "settings": {
            "validation": "outer leave-one-group-out with inner group-based ridge tuning",
            "background_columns": bg_names, "compound_columns": p.columns.astype(str).tolist(),
            "feature_transform": feature_transform, "response_transform": response_transform,
            "feature_transform_scope": "phosphorus predictors only; background covariates are supplied as-is before training-only scaling",
            "alphas": alpha_values.tolist(), "budget": budget,
            "positive_threshold_original_response_units": positive_threshold,
            "bootstrap_repeats": bootstrap_repeats, "seed": seed,
            "interval_scope": "pointwise paired group bootstrap of fixed held-out losses, no multiplicity adjustment",
            "screening_scope": "retrospective ranking of out-of-group predictions",
            "implementation_scope": "reusable implementation, not a replacement for archived manuscript scripts",
        },
    }
