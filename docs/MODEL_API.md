# Fit a response model and predict new samples

```python
import json
import pandas as pd
from oprecap.model import fit_response_model, predict_response_model

# Wide tables: index = sample_id; phosphorus values = nmol P/L.
p = pd.read_csv("training_phosphorus.csv", index_col="sample_id")
y = pd.read_csv("training_responses.csv", index_col="sample_id")
groups = pd.read_csv("training_groups.csv", index_col="sample_id")["region"]

model = fit_response_model(
    p, y, groups,
    feature_mode="molecules",
    feature_transform="log10p1",
    response_transform="log10",
)
with open("response_model.json", "w", encoding="utf-8") as stream:
    json.dump(model, stream, ensure_ascii=False, indent=2, allow_nan=False)

new_p = pd.read_csv("new_phosphorus.csv", index_col="sample_id")
predictions = predict_response_model(new_p, model, budget=8)
predictions.to_csv("predictions.csv", index=False)
```

The model selects the ridge penalty by group-based cross-validation and fits the
final scaler and regression to all supplied training samples. Each response
column is fitted separately. New samples need chemistry and any fitted background
variables; their biological responses and region labels are not required.

## Inputs and options

| Argument | Meaning |
|---|---|
| `p_nm` | Wide molecular phosphorus DataFrame in nmol P/L; compounds are columns |
| `responses` | Wide DataFrame of biological endpoints on their original response scales |
| `groups` | Series identifying training regions or batches; at least two distinct groups |
| `background` | Optional DataFrame of measured background variables |
| `detections` | Optional 0/1 DataFrame with the chemistry compound columns |
| `feature_mode` | `background`, `total_p`, `molecules`, `total_p_and_detection`, or `molecules_and_detection` |
| `feature_transform` | `none`, `log1p` = ln(1+x), or `log10p1` = log10(1+x), applied to phosphorus features |
| `response_transform` | `none`, `log1p`, `log10`, or `log10p1`; log10 requires positive responses |
| `alphas` | Positive ridge penalties searched within the training groups |
| `budget` | Number of new samples selected per endpoint; omit to return rankings only |

Background variables enter all feature modes when supplied and are standardized
inside the training folds. DataFrame rows are aligned by sample ID. Prediction
uses the compound and background order saved in the model. Extra measured columns
are ignored; required columns must be present.

## Output

`predict_response_model` returns `sample_id`, `endpoint`, `predicted_model_scale`,
`predicted_response`, `priority_rank`, and `selected`. Responses are transformed
back to the original input scale. Higher responses rank first; ties are ordered
by sample ID. The JSON artifact contains the complete feature definitions,
scaler parameters, ridge coefficients and selected penalty for each endpoint.
No Python object deserialization or network access is needed to predict.
