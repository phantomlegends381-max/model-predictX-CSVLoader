# Hack Club project hours predictor

Install dependencies, put `train.csv` and `test.csv` beside the script, and run:

```powershell
python -m pip install -r requirements.txt
python predict.py
```

`test.csv` must contain `project_id` and the feature columns, but no label
columns. The script tunes XGBoost with randomized 5-fold cross-validation,
refits the best pipeline on all of `train.csv`, and writes `predictions.csv`
beside `predict.py` with `project_id,hours_spent`. It prints the tuning CV
score and selected parameters. The tuning score is for model selection, not an
unbiased estimate of generalization. The fitted estimator stays in memory; no
serialized model file is saved.

For an better model compare, run nested evaluation without `test.csv`:

```powershell
python predict.py --evaluate
```

This compares Extra Trees, tuned XGBoost, and a PyTorch tabular MLP using
shuffled outer folds. Missing-value imputation and one-hot encoding are fit
within each training fold; the MLP additionally scales numeric features using
only its training rows. The MLP is a residual fully connected network with
LayerNorm, GELU, dropout, AdamW, gradient clipping, a learning-rate schedule,
and early stopping. Image-specific CNNs and ResNet34 are not used because
these project rows are tabular, not images.

Use `--train`, `--test`, or `--output` to select file paths.
`--folds`, `--search-iterations`, and `--random-state` control tuning and
evaluation. If you create `test.csv` by copying rows from `train.csv`, this
checks the prediction workflow only; those rows were already seen during
training, so the resulting predictions do not measure generalization.
