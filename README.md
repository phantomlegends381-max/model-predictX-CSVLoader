# Hack Club project hours predictor

Install dependencies, put `train.csv` and `test.csv` beside the script, and run:

```powershell
python -m pip install -r requirements.txt
python predict.py
```

`test.csv` must contain `project_id` and the feature columns, but no label
columns. The script tunes CatBoost with randomized 5-fold cross-validation,
using native categorical features and a distinct category value for missing
cells. It blends CatBoost with a one-hot encoded HistGradientBoosting model in
log space (58% CatBoost, 42% HistGB), then writes `predictions.csv` beside
`predict.py` with `project_id,hours_spent`. The printed CatBoost tuning score is
for model selection, not an unbiased estimate of blend generalization. No
serialized model file is saved.

To compare models without needing `test.csv`, run nested evaluation:

```powershell
python predict.py --evaluate
```

This compares Extra Trees, tuned XGBoost, CatBoost, a HistGradientBoosting
model, their log-space blend, and a PyTorch tabular MLP using shuffled outer
folds. CatBoost tuning runs only on the corresponding outer training fold.
Missing-value imputation and one-hot encoding are fit within training folds;
the MLP additionally scales numeric features using only its training rows.
Image-specific CNNs and ResNet34 are not used because these project rows are
tabular, not images.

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

This writes `oof_predictions.csv` beside the script. It uses fixed CatBoost
parameters and the production blend for diagnostics; the reported OOF score is
not an unbiased estimate after parameter selection. The folds represent random
projects, not unseen authors, because the dataset contains no author-group ID.
