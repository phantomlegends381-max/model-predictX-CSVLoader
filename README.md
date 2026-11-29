# Hack Club project hours predictor

Install dependencies, put `train.csv` and `test.csv` beside the script, and run:

```powershell
python -m pip install -r requirements.txt
python predict.py
```

`test.csv` must contain `project_id` and the feature columns, but no label
columns. The script tunes a CatBoost regressor with randomized 5-fold
cross-validation, using native categorical features and a distinct category
value for missing cells. It refits the selected model on all of `train.csv` and
writes `predictions.csv` beside `predict.py` with `project_id,hours_spent`.
The printed tuning score is for model selection, not an unbiased estimate of
generalization. The fitted estimator stays in memory; no serialized model file
is saved.

To compare models without needing `test.csv`, run nested evaluation:

```powershell
python predict.py --evaluate
```

This compares Extra Trees, tuned XGBoost, tuned CatBoost, and a PyTorch tabular
MLP using shuffled outer folds. Each CatBoost and XGBoost parameter search runs
only on the corresponding outer training fold. Missing-value imputation and
one-hot encoding are fit within each training fold; the MLP additionally scales
numeric features using only its training rows. The MLP is a residual fully
connected network with LayerNorm, GELU, dropout, AdamW, gradient clipping, a
learning-rate schedule, and early stopping. Image-specific CNNs and ResNet34
are not used because these project rows are tabular, not images.

Use `--train`, `--test`, or `--output` to select file paths.
`--folds`, `--search-iterations`, and `--random-state` control tuning and
evaluation. If you create `test.csv` by copying rows from `train.csv`, this
checks the prediction workflow only; those rows were already seen during
training, so the resulting predictions do not measure generalization.

To inspect out-of-fold errors, high-hour underprediction, feature correlations,
and repeated feature rows, run:

```powershell
python analyze_errors.py
```

This writes `oof_predictions.csv` beside the script. Its fixed CatBoost
parameters are for diagnostics; the reported OOF score is not an unbiased
estimate after parameter selection. The folds represent random projects, not
unseen authors, because the dataset contains no author-group ID.
