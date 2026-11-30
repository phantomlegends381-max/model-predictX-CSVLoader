"""Compare random-project CV with exact-duplicate-grouped CV."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from advanced_pipeline import fit_predict_trees, rmsle_from_log
from predict import load_training_data, make_grouped_cv_splits


def main() -> None:
    features, target, _, numeric_columns, categorical_columns = load_training_data(
        Path("train.csv")
    )
    log_target = np.log1p(target.to_numpy())
    hashes = pd.util.hash_pandas_object(features, index=False).to_numpy()
    folds = 5
    seed = 42
    splitters = {
        "random_projects": list(
            KFold(n_splits=folds, shuffle=True, random_state=seed).split(features)
        ),
        "exact_duplicates_grouped": make_grouped_cv_splits(
            features,
            target,
            folds,
            seed,
            groups=hashes,
        ),
    }

    for split_name, splits in splitters.items():
        oof = {name: np.full(len(target), np.nan) for name in ("lightgbm", "catboost", "xgboost")}
        blend = np.full(len(target), np.nan)
        for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
            predictions = fit_predict_trees(
                features.iloc[train_idx],
                log_target[train_idx],
                features.iloc[valid_idx],
                categorical_columns,
                numeric_columns,
                seed + fold,
            )
            for name in oof:
                oof[name][valid_idx] = np.clip(
                    predictions[name], 0.0, np.log1p(140.7)
                )
            blend[valid_idx] = np.mean(
                np.column_stack([oof[name][valid_idx] for name in oof]), axis=1
            )
            print(
                f"{split_name} fold {fold}/{folds}: "
                f"equal-tree blend RMSLE={rmsle_from_log(log_target[valid_idx], blend[valid_idx]):.5f}",
                flush=True,
            )
        print(f"\n{split_name} pooled OOF RMSLE:")
        for name, predictions in oof.items():
            print(f"  {name}: {rmsle_from_log(log_target, predictions):.5f}")
        print(f"  equal-tree blend: {rmsle_from_log(log_target, blend):.5f}\n")


if __name__ == "__main__":
    main()
