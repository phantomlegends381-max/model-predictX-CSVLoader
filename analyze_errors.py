import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_log_error

from predict import (
    CATBOOST_BLEND_WEIGHT,
    ID_COLUMN,
    LOG_MAX_HOURS,
    MAX_HOURS,
    build_catboost_model,
    build_hist_gradient_boosting_model,
    load_training_data,
    make_grouped_cv_splits,
    prepare_catboost_features,
)


OOF_PARAMETERS = {
    "random_strength": 0.5,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3,
    "iterations": 500,
    "depth": 5,
    "bagging_temperature": 0.5,
}
TARGET_BINS = [-0.001, 10, 30, 60, 100, MAX_HOURS + 0.001]
TARGET_LABELS = ["<10", "10-30", "30-60", "60-100", "100+"]


def summarize_errors(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "n": len(frame),
            "rmsle": np.sqrt(frame["squared_log_error"].mean()),
            "mean_log_residual": frame["log_residual"].mean(),
            "underprediction_rate": (frame["log_residual"] > 0).mean(),
            "max_abs_log_error": frame["log_residual"].abs().max(),
        }
    )


def create_oof_predictions(
    train_path: Path,
    output_path: Path,
    folds: int,
    random_state: int,
) -> None:
    features, target, _, numeric_columns, categorical_columns = load_training_data(
        train_path
    )
    train = pd.read_csv(train_path)
    if ID_COLUMN not in train.columns:
        raise ValueError(f"{train_path} must contain a {ID_COLUMN!r} column")
    if train[ID_COLUMN].duplicated().any():
        raise ValueError(f"{ID_COLUMN!r} must uniquely identify training rows")

    prepared = prepare_catboost_features(features, categorical_columns)
    out_of_fold_predictions = np.full(len(target), np.nan)
    catboost_predictions_oof = np.full(len(target), np.nan)
    hist_predictions_oof = np.full(len(target), np.nan)
    fold_numbers = np.full(len(target), -1)
    cross_validation = make_grouped_cv_splits(
        features,
        target,
        folds,
        random_state,
    )

    for fold, (train_indices, validation_indices) in enumerate(
        cross_validation,
        start=1,
    ):
        model = build_catboost_model(
            OOF_PARAMETERS,
            categorical_columns,
            random_state + fold,
        )
        model.fit(
            prepared.iloc[train_indices],
            np.log1p(target.iloc[train_indices]),
        )
        catboost_log_predictions = np.clip(
            model.predict(prepared.iloc[validation_indices]),
            0,
            LOG_MAX_HOURS,
        )
        hist_gradient_boosting = build_hist_gradient_boosting_model(
            numeric_columns,
            categorical_columns,
            random_state + fold,
        )
        hist_gradient_boosting.fit(
            features.iloc[train_indices],
            np.log1p(target.iloc[train_indices]),
        )
        hist_log_predictions = np.clip(
            hist_gradient_boosting.predict(features.iloc[validation_indices]),
            0,
            LOG_MAX_HOURS,
        )
        blended_log_predictions = np.clip(
            CATBOOST_BLEND_WEIGHT * catboost_log_predictions
            + (1 - CATBOOST_BLEND_WEIGHT) * hist_log_predictions,
            0,
            LOG_MAX_HOURS,
        )
        predictions = np.clip(
            np.expm1(blended_log_predictions),
            0,
            MAX_HOURS,
        )
        catboost_predictions_oof[validation_indices] = np.expm1(
            catboost_log_predictions
        )
        hist_predictions_oof[validation_indices] = np.expm1(hist_log_predictions)
        out_of_fold_predictions[validation_indices] = predictions
        fold_numbers[validation_indices] = fold
        print(
            f"Fold {fold}/{folds} RMSLE: "
            f"{root_mean_squared_log_error(target.iloc[validation_indices], predictions):.5f}",
            flush=True,
        )

    if not np.isfinite(out_of_fold_predictions).all():
        raise RuntimeError("OOF generation did not produce a prediction for every row")

    errors = pd.DataFrame(
        {
            ID_COLUMN: train[ID_COLUMN],
            "hours_true": target,
            "hours_pred": out_of_fold_predictions,
            "catboost_pred": catboost_predictions_oof,
            "histgb_pred": hist_predictions_oof,
            "fold": fold_numbers,
        }
    )
    errors["log_residual"] = np.log1p(errors["hours_true"]) - np.log1p(
        errors["hours_pred"]
    )
    errors["squared_log_error"] = errors["log_residual"] ** 2
    errors["target_bucket"] = pd.cut(
        errors["hours_true"],
        bins=TARGET_BINS,
        labels=TARGET_LABELS,
        right=False,
    )

    metadata_columns = [
        column
        for column in [
            "project_category",
            "url_is_live",
            "hosting_type",
            "author_prior_projects",
            "author_account_age_years",
            "page_weight_kb",
        ]
        if column in train.columns
    ]
    errors = errors.merge(
        train[[ID_COLUMN, *metadata_columns]],
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    if "page_weight_kb" in errors:
        errors["site_metrics_missing"] = errors["page_weight_kb"].isna()

    feature_hashes = pd.util.hash_pandas_object(features, index=False)
    repeated_profiles = (
        pd.DataFrame({"feature_hash": feature_hashes, "fold": fold_numbers})
        .groupby("feature_hash")
        .agg(rows=("fold", "size"), folds=("fold", "nunique"))
    )
    repeated_profiles = repeated_profiles[repeated_profiles["rows"] > 1]
    split_duplicate_profiles = int((repeated_profiles["folds"] > 1).sum())
    if split_duplicate_profiles:
        raise RuntimeError(
            "Repeated feature profiles crossed validation folds: "
            f"{split_duplicate_profiles}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(output_path, index=False)
    print(
        "\nFixed-parameter duplicate-grouped OOF RMSLE: "
        f"{root_mean_squared_log_error(target, out_of_fold_predictions):.5f}"
    )
    print(
        "This is a residual diagnostic, not an unbiased tuned-model score; "
        "the parameters were selected in an earlier search."
    )
    print(
        "\nErrors by true-hours bucket, ranked by RMSLE "
        "(worst band first; max_abs_log_error marks the worst row):"
    )
    bucket_errors = (
        errors.groupby("target_bucket", observed=True)
        .apply(summarize_errors)
        .sort_values("rmsle", ascending=False)
    )
    print(bucket_errors.to_string())
    print(
        "\nRepeated feature profiles crossing CV folds: "
        f"{split_duplicate_profiles}"
    )

    high_hours = errors[errors["hours_true"] >= 60]
    print(
        f"\n60h+ projects: {len(high_hours)}; "
        f"mean true={high_hours['hours_true'].mean():.2f}; "
        f"mean predicted={high_hours['hours_pred'].mean():.2f}; "
        f"underprediction rate={(high_hours['log_residual'] > 0).mean():.1%}"
    )
    for column in [
        "site_metrics_missing",
        "url_is_live",
        "project_category",
        "author_prior_projects",
        "author_account_age_years",
    ]:
        if column in errors:
            print(f"\nErrors by {column}:")
            print(
                errors.groupby(column, dropna=False, observed=True)
                .apply(summarize_errors)
                .to_string()
            )

    numeric_features = features.select_dtypes(include="number")
    for label, values in [
        ("log(hours)", np.log1p(target)),
        ("log residual", errors["log_residual"]),
    ]:
        correlations = numeric_features.corrwith(
            pd.Series(values, index=features.index),
            method="spearman",
        )
        print(f"\nLargest numeric Spearman correlations with {label}:")
        print(correlations.reindex(correlations.abs().sort_values(ascending=False).index)
              .head(15).to_string())

    correlation_matrix = numeric_features.corr(method="spearman").abs()
    upper_triangle = np.triu(
        np.ones(correlation_matrix.shape, dtype=bool),
        k=1,
    )
    correlated_pairs = (
        correlation_matrix.where(upper_triangle)
        .stack()
        .sort_values(ascending=False)
        .head(15)
    )
    print("\nMost correlated numeric feature pairs (Spearman):")
    print(correlated_pairs.to_string())

    duplicate_groups = (
        pd.DataFrame(
            {
                "feature_hash": feature_hashes,
                "hours_true": target.to_numpy(),
            }
        )
        .groupby("feature_hash")["hours_true"]
        .agg(["size", "nunique", "min", "max"])
    )
    duplicate_groups = duplicate_groups[duplicate_groups["size"] > 1]
    print(
        "\nRepeated feature rows: "
        f"{int(duplicate_groups['size'].sum())}; "
        "repeated feature groups with conflicting targets: "
        f"{int((duplicate_groups['nunique'] > 1).sum())}"
    )

    report_columns = [
        column
        for column in [
            ID_COLUMN,
            "hours_true",
            "hours_pred",
            "log_residual",
            "squared_log_error",
            "project_category",
            "url_is_live",
            "page_weight_kb",
        ]
        if column in errors
    ]
    print("\nWorst 20 OOF errors:")
    print(
        errors.nlargest(20, "squared_log_error")[report_columns]
        .to_string(index=False)
    )
    print(f"\nSaved OOF diagnostics to {output_path}")
    print("These folds test random projects, not unseen authors.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate OOF predictions and summarize large RMSLE errors."
    )
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "oof_predictions.csv",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    create_oof_predictions(
        args.train,
        args.output,
        args.folds,
        args.random_state,
    )


if __name__ == "__main__":
    main()
