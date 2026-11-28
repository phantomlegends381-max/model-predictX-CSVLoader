# Hack Club project hours predictor

Install dependencies and run the predictor from the directory containing the CSV
files:

```powershell
python -m pip install -r requirements.txt
python predict.py
```

The script uses only `train.csv`. By default, it compares Extra Trees, XGBoost,
and a PyTorch tabular MLP using five shuffled outer folds. Randomized search
with three inner folds tunes XGBoost without using each outer validation fold.
The MLP uses an early-stopping split taken only from each outer training fold.
The script reports per-fold and mean RMSLE for all models. Use `--train` to
choose a different CSV, `--folds` to change the number of outer folds,
`--search-iterations` to change the XGBoost tuning budget, or `--random-state`
to change the reproducible splits.

All models exclude `project_id` and all three label columns from their
features. Missing-value imputation and one-hot encoding are fit within each
training fold. The PyTorch MLP additionally scales numeric features using only
its training rows. XGBoost tunes tree count, depth, learning rate, row and
feature subsampling, and regularization. The PyTorch model is a residual fully
connected network for tabular data, with LayerNorm, GELU, dropout, AdamW,
gradient clipping, a learning-rate schedule, and early stopping. Its parameter
settings are defined in `TorchTabularRegressor` in `predict.py`. All models
train on `log1p(hours_spent)` and clip predictions to the documented 0–140.7
hour range before RMSLE scoring. Image-specific CNNs and ResNet34 are not used
because these project rows are not image inputs.
