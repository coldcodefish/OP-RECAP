# OP-RECAP

**Molecular phosphorus accounting and biological-response-guided water-quality evaluation**

OP-RECAP evaluates organophosphorus contaminants and their measured transformation products in water. It preserves molecular identity on a common molar phosphorus basis, quantifies the bias of incomplete treatment assessments, compares monitoring panels under fixed testing budgets, and fits endpoint-specific models for prediction and screening of new water samples. Apply it to your own chemistry and, where available, paired biological observations; the original study data, archived analysis scripts and a network service are not required.

[中文使用说明](README_zh.md) · [Calculation methods](docs/METHODS.md) · [Python model API](docs/MODEL_API.md) · [Input and output reference](docs/INPUT_OUTPUT.md)

## Quick start

Python 3.10 or later. From the repository root:

```bash
python -m pip install .

python -m oprecap demo --out results/demo
```

The demo runs phosphorus accounting, panel coverage, treatment evaluation, held-out panel selection, new-sample ranking, grouped model comparison, model fitting and prediction. It generates **synthetic**, explicitly labelled data. The predicted values are examples of software operation, not evidence of environmental toxicity.

## Workflows at a glance

`init` writes blank input templates; `demo` runs the analysis commands in this table end to end on synthetic data. The sections that follow give the full commands and the caveats that govern them.

| Task | Commands | Outputs |
|---|---|---|
| Set up inputs | `init` | Blank CSV templates |
| Measured-target phosphorus accounting | `phosphorus`, `coverage` | Molecular P per sample; panel coverage relative to the reference set |
| Treatment evaluation | `treatment` | Parent and parent-plus-product declines; omission bias |
| Monitoring panel description and selection | `enumerate`, `screen` | Candidate panels; held-out hit gains against random and quota baselines |
| Screening new water samples | `fit-panel`, `rank` | Frozen panel rule; priority list for follow-up bioassays |
| Response comparison and prediction | `compare-models`, `fit-model`, `predict` | Grouped validation results; portable JSON model; endpoint predictions and per-endpoint priority |

## Apply OP-RECAP to your own water samples

```bash
python -m oprecap init --out my_data
```

Fill the generated CSVs with your own measurements. The two chemistry files are always required; the other tables depend on the analysis. For new waters, run `python -m oprecap init --out future_data`, then fill `future_data/chemistry.csv` and (only if needed) `future_data/samples.csv`. Use the same compound metadata as training; response and group labels are not required for new-sample prediction.

| Input | Required fields |
|---|---|
| `compounds.csv` | `compound`, `molecular_weight_g_mol`, `n_p` |
| `chemistry.csv` | `sample_id`, `compound`, `concentration`, `unit` |
| `samples.csv` | `sample_id`, measured endpoint(s), group identifier (e.g. `region` or `batch`), optional measured background variables |
| `pairs.csv` | `comparison_id`, `influent_sample_id`, `effluent_sample_id` |

Concentrations are analyte mass (`ng/L`, `ug/L`, `mg/L`) or analyte molarity (`nmol/L`), not elemental phosphorus mass. For explicit nondetections, provide `detected=false` and a `reporting_limit` in the same unit, and choose `--nd-policy zero`, `half_rl` or `rl` consistently. Set `detected=true` for quantified rows. Missing rows are not zero. See the [input reference](docs/INPUT_OUTPUT.md).

### 1. Evaluate monitoring coverage and treatment

Replace the example analyte names with measured names in your own dataset. No biological calibration is needed for these deterministic calculations.

```bash
python -m oprecap phosphorus --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --out results/phosphorus

python -m oprecap coverage --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --panel TPHP,DPHP --out results/coverage

python -m oprecap treatment --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --pairs my_data/pairs.csv --parent TPHP --product DPHP --out results/treatment
```

Coverage is relative to a measured reference target set, not total water phosphorus. Treatment outputs quantify water-phase concentration decline and the bias from excluding measured products, not whole-system mass removal.

### 2. Choose a monitoring panel and screen future water samples

Use a cohort with measured biological responses for selection and held-out evaluation. Set panel sizes and testing budgets for your study. `--mode leave_one_region_out` evaluates transfer to held-out regions; `screen` defaults to repeated within-region holdouts.

```bash
python -m oprecap screen --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --panel-size 4 --repeats 100 --test-budget 5 --out results/screen

python -m oprecap fit-panel --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --panel-size 4 --objective effect --out results/panel

python -m oprecap rank --chemistry future_data/chemistry.csv --compounds my_data/compounds.csv --model results/panel/selected_panel.json --budget 8 --out results/rank
```

`rank` does not require biological observations for the new samples. It applies the selected, frozen panel rule to the newly measured chemistry. Use `enumerate` to describe candidate panels on a labelled cohort; do not interpret these in-sample results as independent validation.

### 3. Train a response model and predict new water samples

Use `compare-models` to evaluate the incremental value of total molecular P, individual compounds, detection flags and measured background variables under grouped outer validation. Choose meaningful, consistent endpoints and independent training/validation groups.

```bash
python -m oprecap compare-models --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --responses response --background toc,other_pollutant_sum --group-column region --budget 8 --out results/comparison

python -m oprecap fit-model --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --responses response --background toc,other_pollutant_sum --group-column region --feature-mode molecules_and_detection --out results/model

python -m oprecap predict --chemistry future_data/chemistry.csv --compounds my_data/compounds.csv --samples future_data/samples.csv --model results/model/response_model.json --budget 8 --out results/prediction
```

If the input includes nondetections, add the same explicit `--nd-policy` option to all applicable training and prediction commands. The `--background` columns are examples: replace or omit them at training, and supply the same variables, units and preprocessing when predicting. New samples need the trained model's required chemical measurements and fitted background variables, not measured biological responses. Ridge regularization is tuned by grouped cross-validation, and the model is saved as portable JSON. Predictions are returned in the original endpoint scale with per-endpoint priority rankings.

All commands accept `--help`; `--nd-policy` must match the fitted model when predicting or ranking. Outputs are CSV/JSON plus run metadata. Use a fresh output directory or the explicit `--overwrite` option for analysis commands.

## Scientific scope

- No universal pretrained toxicity or ecological-damage model is supplied. Fit and validate the model for the endpoint and environmental domain of interest. Chemistry-only inputs support accounting and treatment assessment, not calibration of a biological response model.
- Screening ranks candidates for follow-up bioassays; it does not diagnose ecological damage, assign regulatory status or establish causation.
- This release is the reusable evaluation software, not a replication of every manuscript analysis. Study-specific reproduction code and data are retained separately.

## Repository and contact

Repository: https://github.com/coldcodefish/OP-RECAP. Please open an issue for questions and bug reports.

## Testing and citation

```bash
python -m unittest discover -s tests -v
```

See [validation](VALIDATION.md), [release notes](CHANGELOG.md), [citation metadata](CITATION.cff), [authors](AUTHORS.md), [MIT software license](LICENSE) and [data scope](DATA_LICENSE.md). The v1.1.1 release will be archived and its DOI added to `CITATION.cff`.
