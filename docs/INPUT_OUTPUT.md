# Input and output reference

CSV files are UTF-8 with headers. Sample IDs are strings; match them across tables. Use one record per sample–compound pair and aggregate replicates explicitly or assign distinct IDs. Use consistent compound identifiers; aliases are not automatically merged.

| Table / column | Meaning |
|---|---|
| compounds: `compound` | Unique molecular identifier |
| `molecular_weight_g_mol` | Positive molecular weight in g/mol for that named analyte |
| `n_p` | Positive integer count of P atoms per molecule |
| chemistry: `sample_id`, `compound` | IDs, same compound name as metadata |
| `concentration`, `unit` | Nonnegative value; `ng/L`, `ug/L`, `mg/L`, or `nmol/L` of analyte |
| `detected` | Optional explicit true/false or 1/0. Fill every row if present. Omit only for all-quantified chemistry. |
| `reporting_limit` | Optional for quantified data; required positive value in the same unit for `half_rl` or `rl` substitution of nondetects |
| samples: `sample_id` | Unique sample ID matching chemistry |
| `region` | Example group column; use independent geography/campaign/replicate groups as appropriate |
| `response` | Example measured biological endpoint, consistently oriented so larger means higher screening priority |
| other columns | User-specified endpoints or background variables in consistent units. Future data need fitted background variables only. |
| pairs: `comparison_id`, `influent_sample_id`, `effluent_sample_id` | Unique pairing ID, inlet and outlet sample identifiers |

For coverage, treatment and learning analyses, measure the required reference/candidate compound set consistently. A missing row is not a nondetection. Do not fill absent measurements with zeros. For censored concentrations, document the chosen substitution and assess sensitivity. Training response and required background columns must be complete and numeric. At least two groups are required for model fitting; nested grouped comparisons need at least three, with more independent groups strongly preferred. Choose response transforms compatible with the observed endpoint; `log10` requires positive responses. Model coefficients are not causal effect estimates. An independently held-out cohort is required to support transfer claims.

## Outputs

| Command | Primary outputs |
|---|---|
| `phosphorus` | `phosphorus_used.csv`, `sample_totals.csv` |
| `coverage` | `coverage.csv`, `coverage_summary.json` |
| `treatment` | `omission_influence.csv`, `pair_treatment.csv` (when parent and product are supplied) |
| `enumerate` | `panels.csv` |
| `screen` | Held-out panel and screening result tables, summaries and regional diagnostics |
| `fit-panel` | `selected_panel.json` |
| `rank` | `ranked_samples.csv` |
| `compare-models` | Grouped held-out predictions, model comparisons and selection metrics |
| `fit-model` | `response_model.json` (endpoint models, transformations, scalers, coefficients, metadata) |
| `predict` | `predictions.csv`: sample, endpoint, original-scale prediction, rank, selected flag |

`run.json` records command options, input basenames and hashes, Python/library versions and software version. `phosphorus_used.csv` records original and substituted concentrations. Output paths are user-selected. Store private training and prediction data outside the public repository or under the ignored local directories. The JSON model retains training sample IDs/group labels, so inspect disclosure permissions before sharing a fitted model.

See [Methods](METHODS.md) for formulas and [Model API](MODEL_API.md) for programmatic use. All commands expose `--help` for complete parameters.
