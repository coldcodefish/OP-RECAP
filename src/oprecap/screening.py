"""Panel coverage, fixed-budget screening and training-only panel selection.

Inputs are samples × compounds in **nmol P/L**, not analyte mass concentrations.
Concentrations, response values and region labels must refer to the same samples.
All rankings use high response as the target. A different biological direction
must be defined by the researcher before calling these functions.

Full-cohort enumeration is descriptive. Repeated stratified holdouts are
internal validation, not independent external validation. Regional quota
expectations use test outcomes only *after* selection as a descriptive audit.
They are never used to choose a panel or rank a test sample.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _fraction(value: float, name: str, *, allow_one: bool = True) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0 or value > 1 or (not allow_one and value == 1):
        bound = "(0, 1]" if allow_one else "(0, 1)"
        raise ValueError(f"{name} must be in {bound}")
    return value


def _ids(index: pd.Index, name: str) -> pd.Index:
    if isinstance(index, pd.MultiIndex):
        raise ValueError(f"{name} must be a one-dimensional identifier index")
    if index.hasnans:
        raise ValueError(f"{name} contains missing identifiers")
    converted = pd.Index([str(x) for x in index])
    if converted.has_duplicates:
        raise ValueError(f"{name} contains duplicate identifiers after string conversion")
    if any(not x.strip() for x in converted):
        raise ValueError(f"{name} contains blank identifiers")
    return converted


def _matrix(p_nm: pd.DataFrame, *, require_positive_totals: bool) -> pd.DataFrame:
    if not isinstance(p_nm, pd.DataFrame) or p_nm.empty:
        raise ValueError("p_nm must be a nonempty samples × compounds DataFrame")
    out = p_nm.copy()
    out.index = _ids(out.index, "sample IDs")
    out.columns = _ids(out.columns, "compound IDs")
    try:
        out = out.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("p_nm contains nonnumeric concentrations") from exc
    values = out.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("p_nm contains missing or nonfinite concentrations. Resolve missingness explicitly first")
    if (values < 0).any():
        raise ValueError("p_nm contains negative concentrations")
    out = out.sort_index().reindex(sorted(out.columns), axis=1)
    if require_positive_totals:
        zero = out.index[out.sum(axis=1) <= 0].tolist()
        if zero:
            raise ValueError(
                "Target-P coverage is undefined for zero-total samples: "
                + ", ".join(zero[:10])
                + ". Define their treatment explicitly before coverage analysis. rank_samples allows zero scores."
            )
    return out


def _series(values: pd.Series, index: pd.Index, name: str, *, numeric: bool) -> pd.Series:
    if not isinstance(values, pd.Series):
        raise ValueError(f"{name} must be a pandas Series indexed by sample ID")
    result = values.copy()
    result.index = _ids(result.index, f"{name} sample IDs")
    if set(result.index) != set(index):
        missing = sorted(set(index) - set(result.index))[:5]
        extra = sorted(set(result.index) - set(index))[:5]
        raise ValueError(f"{name} IDs do not match concentration IDs. Missing={missing}, extra={extra}")
    result = result.reindex(index)
    if result.isna().any():
        raise ValueError(f"{name} contains missing values")
    if numeric:
        try:
            result = result.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} contains nonnumeric values") from exc
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError(f"{name} contains nonfinite values")
    else:
        result = result.astype(str)
        if result.str.strip().eq("").any():
            raise ValueError(f"{name} contains blank values")
    return result


def _panels(p: pd.DataFrame, panel_size: int, max_panels: int) -> tuple[np.ndarray, list[str]]:
    panel_size = _positive_int(panel_size, "panel_size")
    max_panels = _positive_int(max_panels, "max_panels")
    if panel_size > p.shape[1]:
        raise ValueError("panel_size exceeds the number of measured compounds")
    count = math.comb(p.shape[1], panel_size)
    if count > max_panels:
        raise ValueError(f"{count:,} panels exceed max_panels={max_panels:,}. Prespecify a smaller candidate set")
    if count * len(p) > 25_000_000:
        raise ValueError("The score matrix exceeds 25 million cells. Prespecify a smaller candidate set")
    combination = np.asarray(list(itertools.combinations(range(p.shape[1]), panel_size)), dtype=int)
    return combination, [f"panel_{i + 1:06d}" for i in range(count)]


def _threshold(y: np.ndarray, fraction: float, supplied: float | None = None) -> float:
    if supplied is not None:
        supplied = float(supplied)
        if not np.isfinite(supplied):
            raise ValueError("response_threshold must be finite")
        return supplied
    k = max(1, int(math.ceil(_fraction(fraction, "high_response_fraction") * len(y))))
    return float(np.sort(y)[-k])


def _budget(budget: int | None, n: int, fraction: float) -> int:
    if budget is None:
        return max(1, int(math.ceil(_fraction(fraction, "selection_fraction") * n)))
    budget = _positive_int(budget, "budget")
    if budget > n:
        raise ValueError("budget exceeds the number of samples")
    return budget


def _score_matrix(p: pd.DataFrame, panels: np.ndarray) -> np.ndarray:
    # Sum over compounds without allocating a samples × panels × panel_size array.
    values = p.to_numpy()
    scores = np.zeros((len(p), len(panels)), dtype=float)
    for position in range(panels.shape[1]):
        scores += values[:, panels[:, position]]
    return scores


def _training_metrics(scores: np.ndarray, total: np.ndarray, positive: np.ndarray, budget: int):
    selected = np.argsort(-scores, axis=0, kind="stable")[:budget]
    hits = positive[selected].sum(axis=0).astype(int)
    coverage = (scores / total[:, None]).mean(axis=0)
    return hits, coverage


def _chosen(hits: np.ndarray, coverage: np.ndarray, objective: str) -> int:
    panel_order = np.arange(len(hits))
    if objective == "effect":
        return int(np.lexsort((panel_order, -coverage, -hits))[0])
    if objective == "coverage":
        return int(np.lexsort((panel_order, -coverage))[0])
    raise ValueError("objective must be 'effect' or 'coverage'")


def rank_samples(p_nm: pd.DataFrame, panel: Sequence[str] | Mapping, budget: int | None = None) -> pd.DataFrame:
    """Rank unlabeled new samples with a fixed panel's sum of molecular P.

    ``panel`` can be a compound sequence or the dictionary returned by
    :func:`select_panel`. All compounds in the fixed panel must be measured.
    Response data are intentionally not accepted. Score ties are resolved by
    ascending sample ID. ``tied_at_cutoff`` flags all samples whose score equals
    the selected/unselected boundary when that boundary splits a tie.
    """
    p = _matrix(p_nm, require_positive_totals=False)
    if isinstance(panel, Mapping):
        panel = panel.get("compounds")
    if panel is None or isinstance(panel, (str, bytes)):
        raise ValueError("panel must contain a nonempty sequence of compound IDs")
    compounds = [str(x) for x in panel]
    if not compounds or len(set(compounds)) != len(compounds):
        raise ValueError("panel must be nonempty and contain no duplicate compound IDs")
    unknown = sorted(set(compounds) - set(p.columns))
    if unknown:
        raise ValueError(f"Panel compounds are not measured: {unknown}")
    budget = _budget(budget, len(p), 1.0)
    score = p.loc[:, compounds].sum(axis=1)
    order = np.argsort(-score.to_numpy(), kind="stable")
    ranked = pd.DataFrame({"sample_id": p.index[order], "score_nmol_p_L": score.to_numpy()[order]})
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["selected"] = ranked["rank"] <= budget
    tied = budget < len(ranked) and ranked["score_nmol_p_L"].iloc[budget - 1] == ranked["score_nmol_p_L"].iloc[budget]
    ranked["tied_at_cutoff"] = bool(tied) & ranked["score_nmol_p_L"].eq(ranked["score_nmol_p_L"].iloc[budget - 1])
    ranked["zero_score"] = ranked["score_nmol_p_L"].eq(0)
    return ranked


def enumerate_panels(
    p_nm: pd.DataFrame,
    response: pd.Series,
    *,
    panel_size: int = 4,
    budget: int = 16,
    high_response_fraction: float = 0.2,
    response_threshold: float | None = None,
    max_panels: int = 100_000,
) -> pd.DataFrame:
    """Describe all equal-size panels on a complete labeled cohort.

    ``mean_phosphorus_coverage`` is the mean of each sample's panel-P/target-P
    ratio. ``pooled_phosphorus_coverage`` is a different summary, the ratio of
    summed panel P to summed target P. Both denominators contain only the
    supplied measured target compounds, never total phosphorus.

    High responses are >= the supplied threshold, or >= the kth largest
    response with k=ceil(high_response_fraction*n). Ties may produce more than
    k high-response samples. Panels and samples have deterministic lexical-ID
    tie breaking. Selection on this table is exploratory, not validation.
    """
    p = _matrix(p_nm, require_positive_totals=True)
    y = _series(response, p.index, "response", numeric=True).to_numpy()
    budget = _budget(budget, len(p), 0.2)
    threshold = _threshold(y, high_response_fraction, response_threshold)
    positive = y >= threshold
    combinations, names = _panels(p, panel_size, max_panels)
    scores = _score_matrix(p, combinations)
    total = p.sum(axis=1).to_numpy()
    hits, coverage = _training_metrics(scores, total, positive, budget)
    selected = np.argsort(-scores, axis=0, kind="stable")[:budget]
    n_high = int(positive.sum())
    return pd.DataFrame({
        "panel_id": names,
        "compounds_json": [json.dumps(p.columns[c].tolist()) for c in combinations],
        "panel_size": panel_size,
        "mean_phosphorus_coverage": coverage,
        "pooled_phosphorus_coverage": scores.sum(axis=0) / total.sum(),
        "hits": hits,
        "budget": budget,
        "precision": hits / budget,
        "recall": hits / n_high if n_high else np.full(len(hits), np.nan),
        "response_threshold": threshold,
        "n_high_response": n_high,
        "n_samples": len(p),
        "selected_sample_ids_json": [json.dumps(p.index[selected[:, j]].tolist()) for j in range(len(combinations))],
        "evaluation": "full_cohort_descriptive",
    })


def select_panel(
    p_nm: pd.DataFrame,
    response: pd.Series,
    *,
    objective: str = "effect",
    panel_size: int = 4,
    budget: int | None = None,
    selection_fraction: float = 0.2,
    high_response_fraction: float = 0.2,
    response_threshold: float | None = None,
    max_panels: int = 100_000,
) -> dict:
    """Fit and freeze a panel using labeled training data only.

    Use the returned dictionary with ``rank_samples`` on future unlabeled
    samples. Training hit counts are fitting statistics, not evidence of
    generalization. Evaluate the selection procedure with ``evaluate_panels``
    or an independently collected validation cohort before operational use.
    """
    p = _matrix(p_nm, require_positive_totals=True)
    selected_budget = _budget(budget, len(p), selection_fraction)
    table = enumerate_panels(
        p, response, panel_size=panel_size, budget=selected_budget,
        high_response_fraction=high_response_fraction,
        response_threshold=response_threshold, max_panels=max_panels,
    )
    row = table.iloc[_chosen(table["hits"].to_numpy(), table["mean_phosphorus_coverage"].to_numpy(), objective)]
    return {
        "schema_version": 1,
        "concentration_unit": "nmol P/L",
        "score_definition": "sum_of_selected_compound_phosphorus",
        "objective": objective,
        "panel_id": row["panel_id"],
        "compounds": json.loads(row["compounds_json"]),
        "reference_compounds": p.columns.tolist(),
        "panel_size": int(panel_size),
        "response_threshold": float(row["response_threshold"]),
        "high_response_definition": "response >= training threshold",
        "training_sample_count": len(p),
        "training_budget": selected_budget,
        "training_hits": int(row["hits"]),
        "training_mean_phosphorus_coverage": float(row["mean_phosphorus_coverage"]),
        "sample_tie_rule": "ascending sample ID after string conversion",
        "panel_tie_rule": "effect: hits, coverage, lexical panel; coverage: coverage, lexical panel",
        "fit_statistics_are_validation": False,
    }


def _quota_expectation(selected: np.ndarray, positive: np.ndarray, regions: np.ndarray) -> float:
    expected = 0.0
    for region in np.unique(regions):
        all_in_region = regions == region
        k = int((regions[selected] == region).sum())
        expected += k * float(positive[all_in_region].mean())
    return expected


def evaluate_panels(
    p_nm: pd.DataFrame,
    response: pd.Series,
    regions: pd.Series,
    *,
    panel_size: int = 4,
    repeats: int = 1_000,
    train_fraction: float = 0.7,
    selection_fraction: float = 0.2,
    train_budget: int | None = None,
    test_budget: int | None = None,
    high_response_fraction: float = 0.2,
    response_threshold: float | None = None,
    seed: int = 20261122,
    mode: str = "stratified",
    regional_diagnostic: bool = True,
    include_region_prior: bool | None = None,
    max_panels: int = 100_000,
) -> dict:
    """Evaluate training-only panel selection with fixed test bioassay budgets.

    Modes
    -----
    stratified:
        Each region supplies floor(train_fraction*n_region) training samples
        and the remainder for testing. Every region needs both subsets.
        Repeated splits overlap and must not be treated as independent studies.
    leave_one_region_out:
        Each region is held out once. ``repeats`` and ``train_fraction`` do not
        control this mode. A region-prior baseline cannot score a wholly unseen
        region and is excluded. Explicitly requesting it raises an error.

    Every split fixes the high-response threshold from training responses only.
    Effect panels maximize training hits, then training coverage. Coverage
    panels maximize training coverage. Equal panels use lexical compound order.
    Test samples are ranked only from selected-panel chemistry. Region-prior
    scores use training high-response proportions and a separate seeded random
    tie-break independent of test responses. Random hit expectation is k*h/n.

    ``train_budget`` and ``test_budget`` specify absolute sample counts for
    each split. Each may be set independently; an omitted budget uses
    ``ceil(selection_fraction * subset_size)`` as in earlier versions. An
    explicit budget must fit every corresponding training or test subset.

    ``quota_expected_hits`` = sum_r(k_r*h_r/n_r) is calculated after selection
    using held-out labels. It describes region allocation. It is not a fitted
    baseline, causal adjustment, or test of within-region molecular effects.
    """
    p = _matrix(p_nm, require_positive_totals=True)
    y = _series(response, p.index, "response", numeric=True).to_numpy()
    region_values = _series(regions, p.index, "regions", numeric=False).to_numpy()
    groups = np.unique(region_values)
    if len(groups) < 2:
        raise ValueError("At least two regions are required. Supply scientifically meaningful region labels")
    selection_fraction = _fraction(selection_fraction, "selection_fraction")
    if train_budget is not None:
        train_budget = _positive_int(train_budget, "train_budget")
    if test_budget is not None:
        test_budget = _positive_int(test_budget, "test_budget")
    high_response_fraction = _fraction(high_response_fraction, "high_response_fraction")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    if mode not in {"stratified", "leave_one_region_out"}:
        raise ValueError("mode must be 'stratified' or 'leave_one_region_out'")
    if include_region_prior is None:
        include_region_prior = mode == "stratified"
    if mode == "leave_one_region_out" and include_region_prior:
        raise ValueError("A training-region prior is unavailable for a wholly held-out region. Set include_region_prior=False")
    if mode == "stratified":
        repeats = _positive_int(repeats, "repeats")
        train_fraction = _fraction(train_fraction, "train_fraction", allow_one=False)
        for group in groups:
            n = int((region_values == group).sum())
            n_train = int(math.floor(train_fraction * n))
            if n_train < 1 or n_train >= n:
                raise ValueError(f"Region {group!r} with {n} samples cannot supply both training and test samples at train_fraction={train_fraction}")
    else:
        repeats = len(groups)

    combinations, panel_ids = _panels(p, panel_size, max_panels)
    scores = _score_matrix(p, combinations)
    total = p.sum(axis=1).to_numpy()
    compound_lists = [p.columns[c].tolist() for c in combinations]
    detail_rows, split_rows = [], []
    for iteration in range(repeats):
        if mode == "stratified":
            rng = np.random.default_rng(np.random.SeedSequence([seed, iteration, 1701]))
            training = []
            for group in groups:
                group_indices = np.flatnonzero(region_values == group)
                training.extend(rng.permutation(group_indices)[:int(math.floor(train_fraction * len(group_indices)))])
            train = np.asarray(sorted(training), dtype=int)
            test = np.setdiff1d(np.arange(len(p)), train, assume_unique=True)
            held_out_region = None
        else:
            held_out_region = str(groups[iteration])
            test = np.flatnonzero(region_values == groups[iteration])
            train = np.flatnonzero(region_values != groups[iteration])

        threshold = _threshold(y[train], high_response_fraction, response_threshold)
        positive_train = y[train] >= threshold
        # This test-label vector is used only in evaluation and the diagnostic.
        positive_test = y[test] >= threshold
        for name, requested, size in (("train_budget", train_budget, len(train)),
                                      ("test_budget", test_budget, len(test))):
            if requested is not None and requested > size:
                subset = "training" if name == "train_budget" else "test"
                raise ValueError(
                    f"{name}={requested} exceeds the {size} {subset} samples "
                    f"in split {iteration + 1}"
                    + (f" (held-out region {held_out_region!r})" if held_out_region is not None else "")
                )
        actual_train_budget = _budget(train_budget, len(train), selection_fraction)
        actual_test_budget = _budget(test_budget, len(test), selection_fraction)
        train_hits, train_coverage = _training_metrics(scores[train], total[train], positive_train, actual_train_budget)
        test_regions = region_values[test]
        selected_strategies = []
        for objective in ("coverage", "effect"):
            chosen = _chosen(train_hits, train_coverage, objective)
            test_scores = scores[test, chosen]
            selected = np.argsort(-test_scores, kind="stable")[:actual_test_budget]
            selected_strategies.append({
                "strategy": objective, "selected": selected,
                "panel_id": panel_ids[chosen], "compounds_json": json.dumps(compound_lists[chosen]),
                "training_hits": int(train_hits[chosen]),
                "training_coverage": float(train_coverage[chosen]),
                "test_coverage": float((test_scores / total[test]).mean()),
            })
        if include_region_prior:
            train_prevalence = {g: float(positive_train[region_values[train] == g].mean()) for g in groups}
            prior_score = np.array([train_prevalence[g] for g in test_regions])
            tie_rng = np.random.default_rng(np.random.SeedSequence([seed, iteration, 2909]))
            selected = np.lexsort((tie_rng.random(len(test)), -prior_score))[:actual_test_budget]
            selected_strategies.append({
                "strategy": "region_prior", "selected": selected,
                "panel_id": None, "compounds_json": "[]",
                "training_hits": np.nan, "training_coverage": np.nan, "test_coverage": np.nan,
            })

        for row in selected_strategies:
            selected = row.pop("selected")
            hits = int(positive_test[selected].sum())
            quota = _quota_expectation(selected, positive_test, test_regions) if regional_diagnostic else np.nan
            detail_rows.append({
                "split_id": iteration + 1, "mode": mode, "held_out_region": held_out_region,
                **row,
                "threshold": threshold, "n_train": len(train), "n_test": len(test),
                "train_budget": actual_train_budget, "test_budget": actual_test_budget,
                "test_high_response_count": int(positive_test.sum()),
                "hits": hits, "precision": hits / actual_test_budget,
                "recall": hits / positive_test.sum() if positive_test.sum() else np.nan,
                "random_expected_hits": actual_test_budget * float(positive_test.mean()),
                "quota_expected_hits": quota,
                "excess_over_quota_expectation": hits - quota,
                "selected_sample_ids_json": json.dumps(p.index[test[selected]].tolist()),
                "selected_regions_json": json.dumps(test_regions[selected].tolist()),
            })
        split_rows.append({
            "split_id": iteration + 1, "mode": mode, "held_out_region": held_out_region,
            "training_sample_ids_json": json.dumps(p.index[train].tolist()),
            "test_sample_ids_json": json.dumps(p.index[test].tolist()),
            "n_train": len(train), "n_test": len(test),
            "threshold": threshold, "train_budget": actual_train_budget, "test_budget": actual_test_budget,
        })

    detail = pd.DataFrame(detail_rows)
    summary = detail.groupby("strategy", sort=False).agg(
        n_splits=("split_id", "count"),
        mean_hits=("hits", "mean"), median_hits=("hits", "median"),
        mean_precision=("precision", "mean"), mean_recall=("recall", "mean"),
        splits_with_defined_recall=("recall", "count"),
        mean_test_budget=("test_budget", "mean"),
        mean_random_expected_hits=("random_expected_hits", "mean"),
        mean_quota_expected_hits=("quota_expected_hits", "mean"),
        mean_excess_over_quota_expectation=("excess_over_quota_expectation", "mean"),
    ).reset_index()
    paired = detail[detail["strategy"].isin(["coverage", "effect"])].pivot(index="split_id", columns="strategy", values="hits")
    difference = paired["effect"] - paired["coverage"]
    baseline_mean = float(paired["coverage"].mean())
    contrasts = pd.DataFrame([{
        "comparison": "effect_minus_coverage", "n_splits": len(paired),
        "mean_hit_difference": float(difference.mean()),
        "relative_mean_hit_gain": float(difference.mean() / baseline_mean) if baseline_mean else np.nan,
        "win_fraction": float((difference > 0).mean()),
        "tie_fraction": float((difference == 0).mean()),
        "loss_fraction": float((difference < 0).mean()),
        "interpretation": "descriptive paired split summary, not independent replications",
    }])
    frequency = detail[detail["strategy"].isin(["coverage", "effect"])].groupby(
        ["strategy", "panel_id", "compounds_json"], sort=False
    ).size().reset_index(name="selection_count")
    frequency["selection_fraction"] = frequency["selection_count"] / repeats
    settings = {
        "mode": mode, "actual_splits": repeats, "seed": seed,
        "panel_size": panel_size, "candidate_panel_count": len(combinations),
        "reference_compounds": p.columns.tolist(), "concentration_unit": "nmol P/L",
        "train_fraction": train_fraction if mode == "stratified" else None,
        "selection_fraction": selection_fraction, "high_response_fraction": high_response_fraction,
        "train_budget": train_budget, "test_budget": test_budget,
        "actual_train_budgets": sorted({int(row["train_budget"]) for row in split_rows}),
        "actual_test_budgets": sorted({int(row["test_budget"]) for row in split_rows}),
        "supplied_response_threshold": response_threshold,
        "response_rule": ">= training-only threshold. Threshold ties can exceed the requested high-response fraction",
        "sample_tie_rule": "ascending sample ID for chemical panels; independent seeded random tie-break for region prior",
        "panel_tie_rule": "effect: training hits, training coverage, lexical compounds; coverage: training coverage, lexical compounds",
        "region_prior_included": bool(include_region_prior),
        "regional_diagnostic": bool(regional_diagnostic),
        "quota_diagnostic_uses_test_outcomes_after_selection": bool(regional_diagnostic),
        "validation_scope": "internal repeated stratified holdout" if mode == "stratified" else "leave-one-region-out validation within the supplied dataset",
        "external_validation": False,
    }
    return {
        "detail": detail, "summary": summary, "splits": pd.DataFrame(split_rows),
        "panel_frequencies": frequency, "contrasts": contrasts, "settings": settings,
    }
