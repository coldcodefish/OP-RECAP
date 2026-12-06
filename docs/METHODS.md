# OP-RECAP calculations

## Molecular phosphorus

For compound concentration C in ng/L, molecular weight M in g/mol and phosphorus atom count nP:

```text
P (nmol P/L) = C × nP / M
P (ug P/L)  = P (nmol P/L) × 30.973761998 / 1000
```

The input concentration is analyte concentration. `convert_to_phosphorus` also handles ug/L, mg/L and nmol analyte/L. Molecular identifiers are retained.

Optional `detected=false` values are substituted by the selected `nd_policy`: `zero`, `half_rl` or `rl`. The default `error` asks for this choice when censored rows are present. Missing measurements remain missing; they are separate from nondetections.

## Panel coverage

For sample s, panel A and the measured reference set J:

```text
C_P(s,A) = sum(P[s,i] for i in A) / sum(P[s,j] for j in J)
```

Outputs include per-sample coverage, the mean of these sample ratios and the pooled ratio. A zero reference total gives undefined coverage.

## Treatment omission bias

```text
R_parent  = 1 − P_parent,out / P_parent,in
R_product = 1 − P_product,out / P_product,in
R_pair    = 1 − (P_parent,out + P_product,out) / (P_parent,in + P_product,in)
Bias (pp) = 100 × (R_parent − R_pair)
```

For positive inlet values, the same bias is:

```text
Bias (pp) = 100 × inlet_product_P_fraction × (R_parent − R_product)
```

The direct expression also evaluates a newly appearing product with zero inlet concentration. Negative declines are retained. `omission_analysis` applies the same calculation to each omitted molecule in a larger target set and ranks its influence. These outputs are water-phase concentration changes.

## Fixed-budget screening

Each panel scores samples using the sum of its molecular phosphorus concentrations. The top K samples are selected:

```text
H_K(A)  = sum(high_response[i] for i in TopK(panel_score[A]))
Gain_K  = H_K(effect_selected_panel) − H_K(coverage_selected_panel)
```

`enumerate_panels` describes all equal-size panels. `evaluate_panels` chooses panels using training samples and evaluates the frozen choices on held-out samples. Response-guided selection maximizes training hits, breaking ties by mean training coverage. Coverage-guided selection maximizes mean training coverage.

Use `train_budget` / `test_budget` for absolute quotas. Otherwise the quota is `ceil(selection_fraction × subset_size)`. Response thresholds can be supplied; otherwise the threshold is the training-set `ceil(high_response_fraction × n_train)`-th highest response. Threshold ties are included. Score ties use ascending sample ID; panel ties use lexical compound order.

Two split designs are available: within-region stratified splits and leave-one-region-out. Region-prior scores use training response proportions. The post-selection regional diagnostic is:

```text
Expected hits conditional on regional quotas = sum(K_region × positives_region / N_region)
```

This diagnostic uses held-out outcomes after selection, separately from the training-derived regional baseline.

## Biological-response models

`compare_information` uses outer leave-one-group-out validation. Inside each training set, group-based cross-validation selects the ridge penalty; feature scaling is fitted within each training fold. The compared inputs are background, background + total P, background + molecular P, and combinations with detection flags.

`fit_response_model` tunes a model on the supplied training cohort and exports JSON with the feature schema, scalers and coefficients. `predict_response_model` applies those coefficients to new samples and returns original-scale responses and priority ranks. See [API](MODEL_API.md).

Feature transforms: identity, `log1p(x)` (natural log), or `log10(1+x)`. Response transforms additionally support `log10(x)`. Total-P predictors use nmol P/L. Background values enter as supplied before scaling. Biological thresholds in `compare_information` use the original response scale.

Group bootstrap intervals summarize paired held-out error differences. The study-specific preprocessing and manuscript reproduction workflows are maintained separately from this reusable software distribution. These general interfaces do not claim to reproduce every study-specific analysis.
