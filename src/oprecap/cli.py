"""Command-line entry points with explicit inputs and auditable output records."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

from . import __version__
from .examples import write_synthetic_example, write_templates
from .phosphorus import convert_to_phosphorus, panel_coverage, summarize_coverage
from .prediction import compare_information
from .model import fit_response_model, predict_response_model
from .screening import enumerate_panels, evaluate_panels, rank_samples, select_panel
from .treatment import omission_analysis, pair_treatment
from .validation import validate_compounds


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path: str | Path) -> pd.DataFrame:
    # Preserve identifiers such as station 001 rather than silently turning them into 1.
    return pd.read_csv(path, encoding="utf-8-sig", dtype={
        "sample_id": str, "compound": str, "comparison_id": str,
        "influent_sample_id": str, "effluent_sample_id": str,
    })


def _list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    items = [v.strip() for v in value.split(",")]
    if any(not x for x in items) or len(set(items)) != len(items):
        raise ValueError("Comma-separated lists must contain unique, nonblank names")
    return items


def _read_p(args) -> pd.DataFrame:
    return convert_to_phosphorus(_csv(args.chemistry), _csv(args.compounds), nd_policy=args.nd_policy)


def _matrix(p: pd.DataFrame, compounds: list[str] | None = None) -> pd.DataFrame:
    matrix = p.pivot(index="sample_id", columns="compound", values="nmol_p_l")
    if compounds is not None:
        missing = sorted(set(compounds) - set(matrix.columns))
        if missing:
            raise ValueError(f"Requested compounds are missing from chemistry: {missing}")
        matrix = matrix.loc[:, compounds]
    if matrix.isna().any().any():
        raise ValueError("The selected chemistry matrix is incomplete. Missing rows are not nondetects or zeros")
    return matrix


def _samples(path: str, p: pd.DataFrame) -> pd.DataFrame:
    samples = _csv(path)
    if "sample_id" not in samples or samples["sample_id"].isna().any() or samples["sample_id"].duplicated().any():
        raise ValueError("samples.csv must have unique, nonmissing sample_id values")
    samples = samples.set_index("sample_id")
    if set(samples.index) != set(p.index):
        raise ValueError("samples.csv and chemistry must contain exactly the same sample IDs")
    return samples.loc[p.index]


def _require(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")


def _save_tables(out: Path, result: dict) -> None:
    for name, value in result.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(out / f"{name}.csv", index=False)
        else:
            _write_json(out / f"{name}.json", value)


def _run_record(out: Path, args) -> None:
    inputs = {}
    for key in ("chemistry", "compounds", "samples", "pairs", "model"):
        path = getattr(args, key, None)
        if path:
            p = Path(path)
            inputs[key] = {"file_name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    arguments = vars(args).copy()
    # Output manifests identify files by basename and digest, avoiding private folder names.
    for key in ("chemistry", "compounds", "samples", "pairs", "model", "out"):
        if arguments.get(key):
            arguments[key] = Path(arguments[key]).name
    _write_json(out / "run.json", {
        "oprecap_version": __version__, "time_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "libraries": versions,
        "arguments": arguments, "inputs": inputs,
    })


def _chemistry_options(parser) -> None:
    parser.add_argument("--chemistry", required=True, help="Long chemistry CSV")
    parser.add_argument("--compounds", required=True, help="Compound properties CSV")
    parser.add_argument("--nd-policy", choices=["error", "zero", "half_rl", "rl"], default="error")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace result files in an existing output directory")


def _screen_options(parser, *, samples=True) -> None:
    _chemistry_options(parser)
    if samples:
        parser.add_argument("--samples", required=True, help="Same-sample response and grouping CSV")
        parser.add_argument("--response-column", default="response")
    parser.add_argument("--candidates", help="Comma-separated candidate compounds. Default: all measured compounds")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oprecap", description="OP-RECAP: phosphorus accounting and decision-oriented water screening")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("init", help="Create blank input templates")
    p.add_argument("--out", required=True)
    p = commands.add_parser("demo", help="Run the toolkit using explicitly synthetic example data")
    p.add_argument("--out", default="results/demo")
    p.add_argument("--skip-models", action="store_true")

    p = commands.add_parser("phosphorus", help="Convert concentrations to molecular phosphorus")
    _chemistry_options(p)
    p = commands.add_parser("coverage", help="Calculate measured-target phosphorus coverage of a fixed panel")
    _chemistry_options(p)
    p.add_argument("--panel", required=True, help="Comma-separated compound names")
    p.add_argument("--reference", help="Comma-separated reference compounds. Default: all measured compounds")

    p = commands.add_parser("treatment", help="Evaluate pair declines and omission influence")
    _chemistry_options(p)
    p.add_argument("--pairs", required=True)
    p.add_argument("--parent", help="Parent compound for a paired calculation")
    p.add_argument("--product", help="Product compound for a paired calculation")
    p.add_argument("--reference", help="Reference compounds for leave-one-compound-out influence")

    p = commands.add_parser("enumerate", help="Describe all equal-size panels on a labeled cohort")
    _screen_options(p)
    p.add_argument("--panel-size", type=int, default=4)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--high-response-fraction", type=float, default=0.2)
    p.add_argument("--response-threshold", type=float)
    p.add_argument("--max-panels", type=int, default=100000)

    p = commands.add_parser("screen", help="Evaluate training-only panel selection on held-out waters")
    _screen_options(p)
    p.add_argument("--group-column", default="region")
    p.add_argument("--panel-size", type=int, default=4)
    p.add_argument("--repeats", type=int, default=1000)
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--selection-fraction", type=float, default=0.2)
    p.add_argument("--train-budget", type=int, help="Fixed training selection budget (overrides the fraction)")
    p.add_argument("--test-budget", type=int, help="Fixed held-out selection budget (overrides the fraction)")
    p.add_argument("--high-response-fraction", type=float, default=0.2)
    p.add_argument("--response-threshold", type=float)
    p.add_argument("--seed", type=int, default=20261122)
    p.add_argument("--mode", choices=["stratified", "leave_one_region_out"], default="stratified")
    p.add_argument("--max-panels", type=int, default=100000)

    p = commands.add_parser("fit-panel", help="Choose a panel on training data and save its fixed rule")
    _screen_options(p)
    p.add_argument("--objective", choices=["effect", "coverage"], default="effect")
    p.add_argument("--panel-size", type=int, default=4)
    p.add_argument("--budget", type=int)
    p.add_argument("--selection-fraction", type=float, default=0.2)
    p.add_argument("--high-response-fraction", type=float, default=0.2)
    p.add_argument("--response-threshold", type=float)
    p.add_argument("--max-panels", type=int, default=100000)

    p = commands.add_parser("rank", help="Rank new, unlabeled waters with a previously fixed panel")
    _chemistry_options(p)
    p.add_argument("--model", required=True, help="selected_panel.json from fit-panel")
    p.add_argument("--budget", type=int, required=True)

    p = commands.add_parser("compare-models", help="Compare summed-P and molecular information with grouped nested ridge models")
    _chemistry_options(p)
    p.add_argument("--samples", required=True)
    p.add_argument("--responses", default="response", help="Comma-separated response columns")
    p.add_argument("--background", help="Comma-separated background covariates")
    p.add_argument("--candidates", help="Comma-separated compounds. Default: all measured compounds")
    p.add_argument("--group-column", default="region")
    p.add_argument("--feature-transform", choices=["none", "log1p", "log10p1"], default="log1p")
    p.add_argument("--response-transform", choices=["none", "log1p", "log10p1", "log10"], default="none")
    p.add_argument("--alphas", default="0.01,0.1,1,10,100")
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--positive-threshold", type=float)
    p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261122)

    p = commands.add_parser("fit-model", help="Fit a response model and save portable JSON coefficients")
    _chemistry_options(p)
    p.add_argument("--samples", required=True)
    p.add_argument("--responses", default="response", help="Comma-separated biological response columns")
    p.add_argument("--background", help="Comma-separated background covariates")
    p.add_argument("--candidates", help="Comma-separated compounds; default: all")
    p.add_argument("--group-column", default="region")
    p.add_argument("--feature-mode", choices=["background", "total_p", "molecules", "total_p_and_detection", "molecules_and_detection"], default="molecules_and_detection")
    p.add_argument("--feature-transform", choices=["none", "log1p", "log10p1"], default="log1p")
    p.add_argument("--response-transform", choices=["none", "log1p", "log10p1", "log10"], default="none")
    p.add_argument("--alphas", default="0.01,0.1,1,10,100")

    p = commands.add_parser("predict", help="Predict biological responses and prioritize new water samples")
    _chemistry_options(p)
    p.add_argument("--model", required=True, help="response_model.json from fit-model")
    p.add_argument("--samples", help="Sample metadata with background covariates used during training")
    p.add_argument("--budget", type=int, help="Number of priority samples per endpoint")
    return parser


def _demo(out: Path, skip_models: bool) -> None:
    data = out / "synthetic_input"
    write_synthetic_example(data)
    common = ["--chemistry", str(data / "chemistry.csv"), "--compounds", str(data / "compounds.csv"), "--nd-policy", "half_rl"]
    sample = ["--samples", str(data / "samples.csv")]
    commands = [
        ["phosphorus", *common, "--out", str(out / "phosphorus")],
        ["coverage", *common, "--panel", "A_PARENT,A_PRODUCT,B_ESTER,E_MARKER", "--out", str(out / "coverage")],
        ["treatment", "--chemistry", str(data / "treatment_chemistry.csv"), "--compounds", str(data / "compounds.csv"),
         "--pairs", str(data / "pairs.csv"), "--parent", "A_PARENT", "--product", "A_PRODUCT", "--out", str(out / "treatment")],
        ["enumerate", *common, *sample, "--budget", "10", "--out", str(out / "enumeration")],
        ["screen", *common, *sample, "--repeats", "30", "--out", str(out / "screening")],
        ["fit-panel", *common, *sample, "--out", str(out / "fitted_panel")],
        ["rank", "--chemistry", str(data / "future_chemistry.csv"), "--compounds", str(data / "compounds.csv"),
         "--model", str(out / "fitted_panel" / "selected_panel.json"), "--nd-policy", "half_rl",
         "--budget", "3", "--out", str(out / "future_ranking")],
    ]
    if not skip_models:
        commands.append(["compare-models", *common, *sample, "--background", "toc,other_pollutant_sum",
                         "--positive-threshold", "2", "--bootstrap-repeats", "100", "--out", str(out / "information_comparison")])
        commands.extend([
            ["fit-model", *common, *sample, "--responses", "response", "--group-column", "region",
             "--background", "toc,other_pollutant_sum", "--feature-mode", "molecules_and_detection",
             "--out", str(out / "fitted_response_model")],
            ["predict", "--chemistry", str(data / "future_chemistry.csv"),
             "--compounds", str(data / "compounds.csv"), "--samples", str(data / "future_samples.csv"),
             "--model", str(out / "fitted_response_model" / "response_model.json"),
             "--nd-policy", "half_rl", "--budget", "3", "--out", str(out / "future_prediction")],
        ])
    for arguments in commands:
        if main(arguments) != 0:
            raise RuntimeError(f"Demo command failed: {arguments[0]}")
    (out / "READ_ME_FIRST.txt").write_text(
        "This is a SYNTHETIC software demonstration. These results are not empirical findings.\n"
        "See each folder's run.json, source CSVs and result CSVs.\n"
        "The model trained here is illustrative only; fit your own model for your own endpoint.\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out = Path(args.out)
    try:
        if out.exists() and any(out.iterdir()) and not getattr(args, "overwrite", False):
            raise ValueError("Output directory is not empty. Choose a new --out directory so a previous run remains intact")
        out.mkdir(parents=True, exist_ok=True)
        if args.command == "init":
            write_templates(out)
        elif args.command == "demo":
            _demo(out, args.skip_models)
        else:
            p = _read_p(args)
            # Save the used values, units and censoring flags for every analysis.
            p.to_csv(out / "phosphorus_used.csv", index=False)
            if args.command == "phosphorus":
                total = p.groupby("sample_id", as_index=False).agg(
                    target_p_nmol_l=("nmol_p_l", "sum"), measured_target_count=("compound", "size"),
                    censored_target_count=("was_censored", "sum"))
                total.to_csv(out / "sample_totals.csv", index=False)
            elif args.command == "coverage":
                coverage = panel_coverage(p, _list(args.panel), reference=_list(args.reference))
                _save_tables(out, {"coverage": coverage, "coverage_summary": summarize_coverage(coverage)})
            elif args.command == "treatment":
                pairs = _csv(args.pairs)
                if bool(args.parent) != bool(args.product):
                    raise ValueError("Provide both --parent and --product, or neither")
                results = {"omission_influence": omission_analysis(p, pairs, reference=_list(args.reference))}
                if args.parent and args.product:
                    results["pair_treatment"] = pair_treatment(p, pairs, args.parent, args.product)
                _save_tables(out, results)
            elif args.command in {"rank", "predict"}:
                model = json.loads(Path(args.model).read_text(encoding="utf-8"))
                if args.command == "rank" and (model.get("concentration_unit") != "nmol P/L" or model.get("score_definition") != "sum_of_selected_compound_phosphorus"):
                    raise ValueError("The frozen panel must specify nmol P/L and the supported sum-of-panel-P score")
                if "nd_policy" in model and model["nd_policy"] != args.nd_policy:
                    raise ValueError("The ND policy differs from the fitted panel. Use the recorded --nd-policy")
                if "compound_properties" in model:
                    frozen = validate_compounds(pd.DataFrame(model["compound_properties"])).set_index("compound")
                    current = validate_compounds(_csv(args.compounds)).set_index("compound")
                    if not set(frozen.index).issubset(current.index):
                        raise ValueError("Compound metadata required by the frozen panel are missing")
                    for column in ("molecular_weight_g_mol", "n_p"):
                        if not np.allclose(frozen[column].to_numpy(), current.loc[frozen.index, column].to_numpy(), rtol=1e-9, atol=1e-12):
                            raise ValueError(f"Frozen panel compound property has changed: {column}")
                if args.command == "rank":
                    mat = _matrix(p, model["compounds"])
                    rank_samples(mat, model, args.budget).to_csv(out / "ranked_samples.csv", index=False)
                else:
                    mat = _matrix(p, model["compound_columns"])
                    backgrounds = model.get("background_columns", [])
                    sample_meta = _samples(args.samples, mat) if args.samples else None
                    if backgrounds and sample_meta is None:
                        raise ValueError("Supply --samples with the background columns stored in the model")
                    if sample_meta is not None:
                        _require(sample_meta, backgrounds)
                    detection = p.pivot(index="sample_id", columns="compound", values="detected").loc[mat.index, mat.columns].astype(int)
                    result = predict_response_model(mat, model,
                        background=sample_meta[backgrounds] if backgrounds else None,
                        detections=detection, budget=args.budget)
                    result.to_csv(out / "predictions.csv", index=False)
            else:
                mat = _matrix(p, _list(args.candidates))
                samples = _samples(args.samples, mat)
                if args.command in {"compare-models", "fit-model"}:
                    endpoints = _list(args.responses)
                    backgrounds = _list(args.background)
                    _require(samples, endpoints + [args.group_column] + (backgrounds or []))
                    detection = p.pivot(index="sample_id", columns="compound", values="detected").loc[mat.index, mat.columns].astype(int)
                    common = dict(background=samples[backgrounds] if backgrounds else None,
                        detections=detection, feature_transform=args.feature_transform,
                        response_transform=args.response_transform,
                        alphas=[float(x) for x in _list(args.alphas)])
                    if args.command == "compare-models":
                        results = compare_information(mat, samples[endpoints], samples[args.group_column],
                            **common, budget=args.budget, positive_threshold=args.positive_threshold,
                            bootstrap_repeats=args.bootstrap_repeats, seed=args.seed)
                        _save_tables(out, results)
                    else:
                        model = fit_response_model(mat, samples[endpoints], samples[args.group_column],
                            **common, feature_mode=args.feature_mode)
                        model["nd_policy"] = args.nd_policy
                        model["compound_properties"] = validate_compounds(_csv(args.compounds)).set_index("compound").loc[mat.columns].reset_index().to_dict("records")
                        model["oprecap_version"] = __version__
                        _write_json(out / "response_model.json", model)
                else:
                    _require(samples, [args.response_column])
                    response = samples[args.response_column]
                    kwargs = dict(panel_size=args.panel_size, high_response_fraction=args.high_response_fraction,
                                  response_threshold=args.response_threshold, max_panels=args.max_panels)
                    if args.command == "enumerate":
                        table = enumerate_panels(mat, response, budget=args.budget, **kwargs)
                        table.to_csv(out / "panels.csv", index=False)
                    elif args.command == "fit-panel":
                        model = select_panel(mat, response, objective=args.objective, budget=args.budget,
                                             selection_fraction=args.selection_fraction, **kwargs)
                        model["nd_policy"] = args.nd_policy
                        model["compound_properties"] = validate_compounds(_csv(args.compounds)).set_index("compound").loc[model["compounds"]].reset_index().to_dict("records")
                        model["response_column"] = args.response_column
                        _write_json(out / "selected_panel.json", model)
                    elif args.command == "screen":
                        _require(samples, [args.group_column])
                        results = evaluate_panels(mat, response, samples[args.group_column], repeats=args.repeats,
                                                  train_fraction=args.train_fraction, selection_fraction=args.selection_fraction,
                                                  train_budget=args.train_budget, test_budget=args.test_budget,
                                                  seed=args.seed, mode=args.mode, **kwargs)
                        _save_tables(out, results)
        _run_record(out, args)
        print(f"Completed {args.command}: {out}")
        return 0
    except (ValueError, KeyError, FileNotFoundError, pd.errors.ParserError) as exc:
        print(f"OP-RECAP input error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
