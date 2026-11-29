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
model, their log-space blend, and a PyTorch tabular MLP using duplicate-safe,
target-stratified grouped outer folds. CatBoost tuning runs only on the
corresponding outer training fold.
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
not an unbiased estimate after parameter selection. Cross-validation keeps
projects with identical feature rows in the same fold to prevent duplicate-row
leakage. The folds still represent random projects, not unseen authors, because
the dataset contains no author-group ID.

## Advanced RMSLE experiments

Run the nested comparison pipeline with:

```powershell
python advanced_pipeline.py
```

It uses the actual `hours_spent` target and target-independent project features.
Exact duplicates are grouped first; a conservative normalized-neighbor check
also groups rows with identical categorical values, identical missingness
patterns, and numeric differences below `--fuzzy-tolerance` IQR units. The
feature rows are anonymized, so these groups are similarity groups, not proof
that two rows are the same project. `StratifiedGroupKFold` uses quantile bins of
`log1p(hours_spent)` and keeps each group intact.

LightGBM, CatBoost, and XGBoost train on log-hours. Blend weights are optimized
from inner-fold OOF predictions and scored on separate outer folds. The
experimental soft-denoising step estimates outliers only from cross-fitted
predictions within each outer training fold; it never adjusts validation
targets. Nested scale/offset calibration and a grouped-split PyTorch MLP
diversity check are also reported. Compare `tree_blend` with
`denoised_tree_blend`, and `tree_neural_blend` with
`calibrated_tree_neural_blend`; do not adopt an adjustment unless its outer OOF
RMSLE improves.

The denoising step is a heuristic experiment, not an estimate of objectively
true hours: the CSV has only one approved-hours label per project. A standard
row-random KFold comparison is intentionally not run because it would split
duplicate-like rows and violate the leakage constraint.

The script writes `advanced_oof_predictions.csv`. Use `--skip-neural` for a
faster tree-only run, or adjust `--folds`, `--inner-folds`, `--max-epochs`, and
`--fuzzy-tolerance`. No date or author identifier exists in this dataset, so
the folds cannot estimate performance on future projects or unseen authors.
