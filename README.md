The script only uses train.csv. By default it compares three models: Extra Trees, XGBoost, and a PyTorch MLP for tabular data. It splits the data into 5 shuffled folds so every model gets tested on data it hasn't seen. For XGBoost, I used randomized search with 3 inner folds to tune it, and that never touches the outer validation fold, so there's no peeking. The MLP also has its own early-stopping split, but that only comes from the outer training fold. At the end it prints the RMSLE for every fold and the mean for each model.
In order to run this.
Install dependencies and run the predictor from the directory containing the CSV
files:
```powershell
python -m pip install -r requirements.txt
python predict.py
```
You can change stuff with a few flags:

--train to use a different CSV
--folds to change how many outer folds you want
--search-iterations to change how long XGBoost tunes
--random-state to change the splits (they stay reproducible)

Every model drops project_id and all three label columns from the features, so no cheating. Missing-value imputation and one-hot encoding happen inside each training fold only. The PyTorch MLP also scales the numeric features, but only using its own training rows.

For XGBoost, the search tunes the number of trees, depth, learning rate, row and feature subsampling, and regularization. The PyTorch model is a residual fully connected network built for tabular data. It uses LayerNorm, GELU, dropout, AdamW, gradient clipping, a learning-rate schedule, and early stopping. All its settings are in TorchTabularRegressor in predict.py.

All the models train on log1p(hours_spent), and predictions get clipped to the documented 0 to 140.7 hour range before scoring RMSLE. I didn't use image CNNs or ResNet34, because these rows aren't images.
