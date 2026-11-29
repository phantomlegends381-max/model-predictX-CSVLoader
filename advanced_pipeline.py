import argparse
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from predict import (
    ID_COLUMN,
    MAX_HOURS,
    TorchTabularRegressor,
    build_catboost_model,
    build_model,
    load_training_data,
    make_grouped_cv_splits,
    prepare_catboost_features,
)


LOGGER = logging.getLogger("advanced_pipeline")
CATBOOST_PARAMETERS = {
    "iterations": 500,
    "depth": 5,
    "learning_rate": 0.05,
    "l2_leaf_reg": 12,
    "random_strength": 0.5,
    "bagging_temperature": 0.5,
}
MODEL_NAMES = ("lightgbm", "catboost", "xgboost")


def build_duplicate_groups(
    features: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    fuzzy_tolerance: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """Cluster identical rows and conservative feature-only near neighbors."""
    if fuzzy_tolerance < 0:
        raise ValueError("fuzzy_tolerance cannot be negative")

    row_count = len(features)
    parents = np.arange(row_count)

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> bool:
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            return False
        parents[second_root] = first_root
        return True

    exact_hashes = pd.util.hash_pandas_object(features, index=False).to_numpy()
    exact_first_rows: dict[int, int] = {}
    for row_index, row_hash in enumerate(exact_hashes):
        first_row = exact_first_rows.setdefault(int(row_hash), row_index)
        union(first_row, row_index)
    exact_group_count = len(np.unique(exact_hashes))

    fuzzy_merges = 0
    numeric = features[numeric_columns].astype(float)
    if fuzzy_tolerance > 0 and numeric_columns:
        medians = numeric.median()
        scales = numeric.quantile(0.75) - numeric.quantile(0.25)
        scales = scales.where(np.isfinite(scales) & (scales > 0), numeric.std())
        scales = scales.where(np.isfinite(scales) & (scales > 0), 1.0)
        normalized = numeric.fillna(medians).sub(medians).div(scales).to_numpy()
        missing_mask = numeric.isna().to_numpy()
        category_hashes = (
            pd.util.hash_pandas_object(
                features[categorical_columns],
                index=False,
            ).to_numpy()
            if categorical_columns
            else np.zeros(row_count, dtype=np.uint64)
        )

        for category_hash in np.unique(category_hashes):
            candidate_rows = np.flatnonzero(category_hashes == category_hash)
            if len(candidate_rows) < 2:
                continue
            radius = fuzzy_tolerance * np.sqrt(len(numeric_columns))
            neighbors = NearestNeighbors(
                radius=radius,
                metric="euclidean",
                n_jobs=1,
            ).fit(normalized[candidate_rows])
            neighbor_rows = neighbors.radius_neighbors(
                normalized[candidate_rows],
                return_distance=False,
            )
            for local_index, nearby_indices in enumerate(neighbor_rows):
                first_row = candidate_rows[local_index]
                for nearby_index in nearby_indices:
                    second_row = candidate_rows[nearby_index]
                    if second_row <= first_row:
                        continue
                    if not np.array_equal(
                        missing_mask[first_row],
                        missing_mask[second_row],
                    ):
                        continue
                    differences = np.abs(
                        normalized[first_row] - normalized[second_row]
                    )
                    if (
                        float(np.sqrt(np.mean(differences**2))) <= fuzzy_tolerance
                        and float(differences.max(initial=0.0))
                        <= fuzzy_tolerance * 4
                    ):
                        fuzzy_merges += int(union(first_row, second_row))

    root_to_group: dict[int, int] = {}
    groups = np.empty(row_count, dtype=np.int64)
    for row_index in range(row_count):
        root = find(row_index)
        groups[row_index] = root_to_group.setdefault(root, len(root_to_group))

    group_sizes = np.bincount(groups)
    summary = {
        "exact_groups": exact_group_count,
        "fuzzy_group_merges": fuzzy_merges,
        "final_groups": len(group_sizes),
        "rows_in_duplicate_groups": int(group_sizes[group_sizes > 1].sum()),
        "largest_group": int(group_sizes.max(initial=1)),
    }
    return groups, summary


def make_tree_models(
    numeric_columns: list[str],
    categorical_columns: list[str],
    random_state: int,
) -> dict[str, Pipeline]:
    lightgbm_model = build_model(
        numeric_columns,
        categorical_columns,
        lgb.LGBMRegressor(
            objective="regression_l2",
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            verbosity=-1,
            n_jobs=1,
            random_state=random_state,
        ),
    )
    xgboost_model = build_model(
        numeric_columns,
        categorical_columns,
        xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=500,
            max_depth=3,
            learning_rate=0.04,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            tree_method="hist",
            n_jobs=1,
            random_state=random_state,
        ),
    )
    return {
        "lightgbm": lightgbm_model,
        "xgboost": xgboost_model,
    }


def fit_predict_trees(
    train_features: pd.DataFrame,
    train_log_target: np.ndarray,
    validation_features: pd.DataFrame,
    categorical_columns: list[str],
    numeric_columns: list[str],
    random_state: int,
) -> dict[str, np.ndarray]:
    models = make_tree_models(
        numeric_columns,
        categorical_columns,
        random_state,
    )
    prepared_train = prepare_catboost_features(train_features, categorical_columns)
    prepared_validation = prepare_catboost_features(
        validation_features,
        categorical_columns,
    )
    catboost_model = build_catboost_model(
        CATBOOST_PARAMETERS,
        categorical_columns,
        random_state,
    )
    catboost_model.fit(prepared_train, train_log_target)

    predictions: dict[str, np.ndarray] = {
        "catboost": np.asarray(
            catboost_model.predict(prepared_validation),
            dtype=float,
        )
    }
    for name, model in models.items():
        model.fit(train_features, train_log_target)
        predictions[name] = np.asarray(
            model.predict(validation_features),
            dtype=float,
        )
    return predictions


def fit_predict_neural(
    train_features: pd.DataFrame,
    train_log_target: np.ndarray,
    validation_features: pd.DataFrame,
    groups: np.ndarray,
    numeric_columns: list[str],
    categorical_columns: list[str],
    random_state: int,
    max_epochs: int,
) -> np.ndarray:
    model = TorchTabularRegressor(
        numeric_columns,
        categorical_columns,
        max_epochs=max_epochs,
        patience=10,
        random_state=random_state,
    )
    model.fit(train_features, train_log_target, groups=groups)
    return np.asarray(model.predict(validation_features), dtype=float)


def clipped_log_predictions(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, np.log1p(MAX_HOURS))


def rmsle_from_log(
    log_target: np.ndarray,
    log_prediction: np.ndarray,
) -> float:
    prediction = clipped_log_predictions(log_prediction)
    return float(np.sqrt(np.mean((log_target - prediction) ** 2)))


def optimize_simplex_weights(
    prediction_matrix: np.ndarray,
    log_target: np.ndarray,
) -> np.ndarray:
    model_count = prediction_matrix.shape[1]
    initial = np.full(model_count, 1.0 / model_count)

    def objective(weights: np.ndarray) -> float:
        prediction = clipped_log_predictions(prediction_matrix @ weights)
        return float(np.mean((log_target - prediction) ** 2))

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * model_count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Blend optimization failed: {result.message}")
    return result.x


def crossfit_blend_predictions(
    prediction_matrix: np.ndarray,
    log_target: np.ndarray,
    fold_ids: np.ndarray,
) -> np.ndarray:
    """Predict each inner fold using blend weights fit on the other folds."""
    result = np.full(len(log_target), np.nan)
    for fold in np.unique(fold_ids):
        fit_mask = fold_ids != fold
        validation_mask = fold_ids == fold
        weights = optimize_simplex_weights(
            prediction_matrix[fit_mask],
            log_target[fit_mask],
        )
        result[validation_mask] = clipped_log_predictions(
            prediction_matrix[validation_mask] @ weights
        )
    if not np.isfinite(result).all():
        raise RuntimeError("Cross-fitted blend did not predict every training row")
    return result


def fit_log_calibration(
    log_prediction: np.ndarray,
    log_target: np.ndarray,
) -> tuple[float, float]:
    def objective(parameters: np.ndarray) -> float:
        scale, offset = parameters
        calibrated = clipped_log_predictions(scale * log_prediction + offset)
        return float(np.mean((log_target - calibrated) ** 2))

    result = minimize(
        objective,
        np.array([1.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.0, 2.0), (-1.0, 1.0)],
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Calibration optimization failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


def soft_denoise_targets(
    log_target: np.ndarray,
    oof_prediction: np.ndarray,
    *,
    mad_multiplier: float,
    strength: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Soft-shrink cross-fitted residual outliers; this is not latent-truth recovery."""
    if mad_multiplier <= 0:
        raise ValueError("mad_multiplier must be positive")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")
    residuals = log_target - oof_prediction
    residual_center = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - residual_center)))
    robust_scale = 1.4826 * mad
    if robust_scale <= 1e-12:
        robust_scale = float(np.std(residuals))
    threshold = mad_multiplier * robust_scale
    outliers = np.abs(residuals - residual_center) > threshold
    adjusted = log_target.copy()
    adjusted[outliers] = (
        (1 - strength) * log_target[outliers]
        + strength * oof_prediction[outliers]
    )
    return adjusted, outliers, threshold


def run_pipeline(
    train_path: Path,
    output_path: Path,
    *,
    folds: int,
    inner_folds: int,
    random_state: int,
    fuzzy_tolerance: float,
    denoise_mad_multiplier: float,
    denoise_strength: float,
    max_epochs: int,
    include_neural: bool,
) -> dict[str, float]:
    features, target, _, numeric_columns, categorical_columns = load_training_data(
        train_path
    )
    train_frame = pd.read_csv(train_path)
    if ID_COLUMN not in train_frame:
        raise ValueError(f"{train_path} must contain a {ID_COLUMN!r} column")
    if train_frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{ID_COLUMN!r} must uniquely identify training rows")
    if folds < 2 or inner_folds < 2:
        raise ValueError("Both outer and inner fold counts must be at least 2")
    log_target = np.log1p(target.to_numpy(dtype=float))
    groups, duplicate_summary = build_duplicate_groups(
        features,
        numeric_columns,
        categorical_columns,
        fuzzy_tolerance=fuzzy_tolerance,
    )
    LOGGER.info(
        "Duplicate grouping: exact groups=%d, fuzzy merges=%d, final groups=%d, "
        "rows in duplicate groups=%d, largest group=%d (normalized tolerance=%.4f IQR)",
        duplicate_summary["exact_groups"],
        duplicate_summary["fuzzy_group_merges"],
        duplicate_summary["final_groups"],
        duplicate_summary["rows_in_duplicate_groups"],
        duplicate_summary["largest_group"],
        fuzzy_tolerance,
    )
    grouped_targets = pd.DataFrame(
        {"group": groups, "target": target.to_numpy()}
    ).groupby("group")["target"].agg(["size", "min", "max"])
    repeated_targets = grouped_targets[grouped_targets["size"] > 1]
    conflicting_targets = repeated_targets[
        (repeated_targets["max"] - repeated_targets["min"]) > 1e-9
    ]
    LOGGER.info(
        "Repeated feature groups with conflicting hours_spent: %d of %d; "
        "target denoising remains an experiment, not true-label recovery.",
        len(conflicting_targets),
        len(repeated_targets),
    )
    LOGGER.info(
        "Validation uses duplicate-safe StratifiedGroupKFold; no row-random "
        "KFold comparator is run because it would split similar rows."
    )
    outer_splits = make_grouped_cv_splits(
        features,
        target,
        folds,
        random_state,
        groups=groups,
    )
    columns = list(MODEL_NAMES)
    if include_neural:
        columns.append("neural")

    raw_oof = {name: np.full(len(target), np.nan) for name in columns}
    blended_oof = {
        "tree_blend": np.full(len(target), np.nan),
        "denoised_tree_blend": np.full(len(target), np.nan),
        "calibrated_tree_blend": np.full(len(target), np.nan),
    }
    if include_neural:
        blended_oof["tree_neural_blend"] = np.full(len(target), np.nan)
        blended_oof["calibrated_tree_neural_blend"] = np.full(len(target), np.nan)
    fold_ids = np.full(len(target), -1, dtype=int)
    fold_tree_weights: list[np.ndarray] = []
    fold_neural_weights: list[np.ndarray] = []
    calibration_parameters: list[tuple[float, float]] = []
    neural_calibration_parameters: list[tuple[float, float]] = []
    denoised_any_fold = np.zeros(len(target), dtype=bool)

    for outer_fold, (outer_train, outer_valid) in enumerate(outer_splits, start=1):
        train_features = features.iloc[outer_train]
        validation_features = features.iloc[outer_valid]
        train_target = log_target[outer_train]
        train_groups = groups[outer_train]
        inner_splits = make_grouped_cv_splits(
            train_features,
            target.iloc[outer_train],
            inner_folds,
            random_state + outer_fold,
            groups=train_groups,
        )
        for inner_train, inner_valid in inner_splits:
            if np.intersect1d(
                train_groups[inner_train],
                train_groups[inner_valid],
            ).size:
                raise RuntimeError(
                    f"Duplicate group leakage in inner fold for outer fold {outer_fold}"
                )
        inner_predictions = {
            name: np.full(len(outer_train), np.nan) for name in columns
        }
        inner_fold_ids = np.full(len(outer_train), -1, dtype=int)

        for inner_fold, (inner_train, inner_valid) in enumerate(inner_splits, start=1):
            LOGGER.info(
                "Outer fold %d/%d: fitting inner fold %d/%d",
                outer_fold,
                folds,
                inner_fold,
                inner_folds,
            )
            inner_models = fit_predict_trees(
                train_features.iloc[inner_train],
                train_target[inner_train],
                train_features.iloc[inner_valid],
                categorical_columns,
                numeric_columns,
                random_state + outer_fold * 100 + inner_fold,
            )
            for name, prediction in inner_models.items():
                inner_predictions[name][inner_valid] = clipped_log_predictions(
                    prediction
                )
            if include_neural:
                inner_predictions["neural"][inner_valid] = clipped_log_predictions(
                    fit_predict_neural(
                        train_features.iloc[inner_train],
                        train_target[inner_train],
                        train_features.iloc[inner_valid],
                        train_groups[inner_train],
                        numeric_columns,
                        categorical_columns,
                        random_state + outer_fold * 100 + inner_fold,
                        max_epochs,
                    )
                )
            inner_fold_ids[inner_valid] = inner_fold

        if any(not np.isfinite(values).all() for values in inner_predictions.values()):
            raise RuntimeError(f"Outer fold {outer_fold} has incomplete inner OOF data")
        tree_matrix = np.column_stack(
            [inner_predictions[name] for name in MODEL_NAMES]
        )
        tree_weights = optimize_simplex_weights(tree_matrix, train_target)
        fold_tree_weights.append(tree_weights)
        LOGGER.info(
            "Outer fold %d tree blend weights: %s",
            outer_fold,
            dict(zip(MODEL_NAMES, tree_weights.round(4))),
        )
        inner_tree_blend = clipped_log_predictions(tree_matrix @ tree_weights)
        crossfit_denoise_blend = crossfit_blend_predictions(
            tree_matrix,
            train_target,
            inner_fold_ids,
        )
        denoised_target, outlier_mask, residual_threshold = soft_denoise_targets(
            train_target,
            crossfit_denoise_blend,
            mad_multiplier=denoise_mad_multiplier,
            strength=denoise_strength,
        )
        denoised_any_fold[outer_train[outlier_mask]] = True
        LOGGER.info(
            "Outer fold %d: denoising %d/%d training labels "
            "(threshold=%.4f log-hours; strength=%.2f)",
            outer_fold,
            int(outlier_mask.sum()),
            len(train_target),
            residual_threshold,
            denoise_strength,
        )

        outer_raw_predictions = fit_predict_trees(
            train_features,
            train_target,
            validation_features,
            categorical_columns,
            numeric_columns,
            random_state + outer_fold,
        )
        outer_denoised_predictions = fit_predict_trees(
            train_features,
            denoised_target,
            validation_features,
            categorical_columns,
            numeric_columns,
            random_state + outer_fold,
        )
        for name, prediction in outer_raw_predictions.items():
            raw_oof[name][outer_valid] = clipped_log_predictions(prediction)
        outer_tree_matrix = np.column_stack(
            [
                clipped_log_predictions(outer_raw_predictions[name])
                for name in MODEL_NAMES
            ]
        )
        tree_blend = clipped_log_predictions(outer_tree_matrix @ tree_weights)
        denoised_tree_matrix = np.column_stack(
            [
                clipped_log_predictions(outer_denoised_predictions[name])
                for name in MODEL_NAMES
            ]
        )
        denoised_blend = clipped_log_predictions(
            denoised_tree_matrix @ tree_weights
        )

        scale, offset = fit_log_calibration(inner_tree_blend, train_target)
        LOGGER.info(
            "Outer fold %d nested tree calibration: scale=%.4f, offset=%.4f",
            outer_fold,
            scale,
            offset,
        )
        calibrated_tree_blend = clipped_log_predictions(
            scale * tree_blend + offset
        )
        blended_oof["tree_blend"][outer_valid] = tree_blend
        blended_oof["denoised_tree_blend"][outer_valid] = denoised_blend
        blended_oof["calibrated_tree_blend"][outer_valid] = calibrated_tree_blend
        calibration_parameters.append((scale, offset))

        if include_neural:
            neural_weights = optimize_simplex_weights(
                np.column_stack(
                    [inner_predictions[name] for name in (*MODEL_NAMES, "neural")]
                ),
                train_target,
            )
            fold_neural_weights.append(neural_weights)
            LOGGER.info(
                "Outer fold %d tree+neural blend weights: %s",
                outer_fold,
                dict(zip((*MODEL_NAMES, "neural"), neural_weights.round(4))),
            )
            outer_neural_prediction = clipped_log_predictions(
                fit_predict_neural(
                    train_features,
                    train_target,
                    validation_features,
                    train_groups,
                    numeric_columns,
                    categorical_columns,
                    random_state + outer_fold,
                    max_epochs,
                )
            )
            raw_oof["neural"][outer_valid] = outer_neural_prediction
            neural_blend = clipped_log_predictions(
                np.column_stack(
                    [outer_raw_predictions[name] for name in MODEL_NAMES]
                    + [outer_neural_prediction]
                )
                @ neural_weights
            )
            inner_neural_blend = clipped_log_predictions(
                np.column_stack(
                    [inner_predictions[name] for name in (*MODEL_NAMES, "neural")]
                )
                @ neural_weights
            )
            neural_scale, neural_offset = fit_log_calibration(
                inner_neural_blend,
                train_target,
            )
            neural_calibration_parameters.append((neural_scale, neural_offset))
            blended_oof["tree_neural_blend"][outer_valid] = neural_blend
            blended_oof["calibrated_tree_neural_blend"][outer_valid] = (
                clipped_log_predictions(
                    neural_scale * neural_blend + neural_offset
                )
            )

        fold_ids[outer_valid] = outer_fold
        if np.intersect1d(groups[outer_train], groups[outer_valid]).size:
            raise RuntimeError(f"Duplicate group leakage in outer fold {outer_fold}")
        LOGGER.info(
            "Outer fold %d/%d complete: raw tree blend RMSLE=%.5f; "
            "denoised tree blend RMSLE=%.5f; calibrated tree blend RMSLE=%.5f",
            outer_fold,
            folds,
            rmsle_from_log(log_target[outer_valid], tree_blend),
            rmsle_from_log(log_target[outer_valid], denoised_blend),
            rmsle_from_log(log_target[outer_valid], calibrated_tree_blend),
        )
        if include_neural:
            LOGGER.info(
                "Outer fold %d: raw tree+neural blend RMSLE=%.5f; "
                "calibrated tree+neural blend RMSLE=%.5f",
                outer_fold,
                rmsle_from_log(log_target[outer_valid], neural_blend),
                rmsle_from_log(
                    log_target[outer_valid],
                    blended_oof["calibrated_tree_neural_blend"][outer_valid],
                ),
            )

    all_predictions = {**raw_oof, **blended_oof}
    if any(not np.isfinite(values).all() for values in all_predictions.values()):
        raise RuntimeError("Outer CV did not produce predictions for every row")
    if (fold_ids < 1).any():
        raise RuntimeError("Outer CV did not assign every row to a validation fold")

    scores = {
        name: rmsle_from_log(log_target, prediction)
        for name, prediction in all_predictions.items()
    }
    LOGGER.info("Duplicate-safe outer OOF RMSLE (raw targets):")
    for name, score in sorted(scores.items(), key=lambda item: item[1]):
        LOGGER.info("  %-32s %.5f", name, score)
    LOGGER.info(
        "Average inner-fold tree blend weights: %s",
        dict(zip(MODEL_NAMES, np.mean(fold_tree_weights, axis=0).round(4))),
    )
    if include_neural:
        LOGGER.info(
            "Average inner-fold tree+neural weights: %s",
            dict(
                zip(
                    (*MODEL_NAMES, "neural"),
                    np.mean(fold_neural_weights, axis=0).round(4),
                )
            ),
        )
    LOGGER.info(
        "Mean nested calibration: scale=%.4f, offset=%.4f",
        float(np.mean([item[0] for item in calibration_parameters])),
        float(np.mean([item[1] for item in calibration_parameters])),
    )
    LOGGER.info(
        "Unique training labels softly denoised in at least one outer fold: %d",
        int(denoised_any_fold.sum()),
    )
    target_buckets = pd.cut(
        target,
        bins=[-np.inf, 10, 30, 60, 100, np.inf],
        labels=["<10", "10-30", "30-60", "60-100", "100+"],
        right=False,
    )
    LOGGER.info("Duplicate-safe outer OOF RMSLE by true-hours band:")
    segment_models = [
        "tree_blend",
        "denoised_tree_blend",
        "calibrated_tree_blend",
    ]
    if include_neural:
        segment_models.extend(
            ["tree_neural_blend", "calibrated_tree_neural_blend"]
        )
    for band in target_buckets.cat.categories:
        mask = target_buckets == band
        band_scores = {
            name: rmsle_from_log(log_target[mask], blended_oof[name][mask])
            for name in segment_models
        }
        LOGGER.info(
            "  %s (n=%d): %s",
            band,
            int(mask.sum()),
            {name: round(score, 5) for name, score in band_scores.items()},
        )
        LOGGER.info(
            "    unique labels denoised in at least one fold: %d",
            int((denoised_any_fold & mask.to_numpy()).sum()),
        )
    if neural_calibration_parameters:
        LOGGER.info(
            "Mean nested tree+neural calibration: scale=%.4f, offset=%.4f",
            float(np.mean([item[0] for item in neural_calibration_parameters])),
            float(np.mean([item[1] for item in neural_calibration_parameters])),
        )

    output = pd.DataFrame(
        {
            ID_COLUMN: train_frame[ID_COLUMN],
            "hours_true": target,
            "fold": fold_ids,
        }
    )
    for name, prediction in all_predictions.items():
        output[f"log_pred_{name}"] = prediction
        output[f"hours_pred_{name}"] = np.expm1(prediction)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    LOGGER.info("Saved leak-free OOF predictions to %s", output_path)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Leak-free duplicate-grouped RMSLE pipeline for project hours."
        )
    )
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "advanced_oof_predictions.csv",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--fuzzy-tolerance", type=float, default=0.01)
    parser.add_argument("--denoise-mad-multiplier", type=float, default=2.5)
    parser.add_argument("--denoise-strength", type=float, default=0.5)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    torch.manual_seed(args.random_state)
    run_pipeline(
        args.train,
        args.output,
        folds=args.folds,
        inner_folds=args.inner_folds,
        random_state=args.random_state,
        fuzzy_tolerance=args.fuzzy_tolerance,
        denoise_mad_multiplier=args.denoise_mad_multiplier,
        denoise_strength=args.denoise_strength,
        max_epochs=args.max_epochs,
        include_neural=not args.skip_neural,
    )


if __name__ == "__main__":
    main()
