import argparse
from pathlib import Path
import logging
import lightgbm as lgb
import xgboost as xgb
from pandas.api.types import is_numeric_dtype
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from pandas.api.types import is_bool_dtype, is_object_dtype, is_string_dtype
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import (
    ParameterSampler,
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor


TARGET = "hours_spent"
LABEL_COLUMNS = {TARGET, "log_hours", "hours_bucket"}
ID_COLUMN = "project_id"
MAX_HOURS = 140.7
CATBOOST_BLEND_WEIGHT = 0.58
LOG_MAX_HOURS = float(np.log1p(MAX_HOURS))
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "predictions.csv"
XGBOOST_PARAMETER_SPACE = {
    "regressor__n_estimators": [150, 250, 400],
    "regressor__max_depth": [2, 3, 4, 5],
    "regressor__learning_rate": [0.02, 0.04, 0.06, 0.08, 0.1],
    "regressor__min_child_weight": [1, 3, 5],
    "regressor__subsample": [0.7, 0.85, 1.0],
    "regressor__colsample_bytree": [0.7, 0.85, 1.0],
    "regressor__reg_alpha": [0, 0.01, 0.1],
    "regressor__reg_lambda": [1, 3, 8],
    "regressor__gamma": [0, 0.05, 0.2],
}
CATBOOST_PARAMETER_SPACE = {
    "iterations": [350, 500, 700],
    "depth": [4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.08],
    "l2_leaf_reg": [3, 7, 12],
    "random_strength": [0.1, 0.5, 1.5],
    "bagging_temperature": [0, 0.5, 1.5],
}


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    scale_numeric: bool = False,
    dense_output: bool = False,
) -> ColumnTransformer:
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense_output,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def build_model(
    numeric_columns: list[str],
    categorical_columns: list[str],
    regressor: RegressorMixin,
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocessing",
                build_preprocessor(numeric_columns, categorical_columns),
            ),
            ("regressor", regressor),
        ]
    )


class ResidualMLPBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width * 2)
        self.contract = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.norm(inputs)
        values = self.dropout(torch.nn.functional.gelu(self.expand(values)))
        values = self.dropout(self.contract(values))
        return inputs + values


class TabularMLP(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        residual_blocks: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual_layers = nn.Sequential(
            *(ResidualMLPBlock(hidden_size, dropout) for _ in range(residual_blocks))
        )
        self.output_layer = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.input_layer(inputs)
        values = self.residual_layers(values)
        return self.output_layer(values).squeeze(-1)


class TorchTabularRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        numeric_columns: list[str],
        categorical_columns: list[str],
        hidden_size: int = 128,
        residual_blocks: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        batch_size: int = 128,
        max_epochs: int = 150,
        patience: int = 15,
        random_state: int = 42,
    ) -> None:
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.hidden_size = hidden_size
        self.residual_blocks = residual_blocks
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    def _make_network(self, input_size: int, seed: int) -> TabularMLP:
        torch.manual_seed(seed)
        return TabularMLP(
            input_size,
            self.hidden_size,
            self.residual_blocks,
            self.dropout,
        )

    def _train(
        self,
        features: np.ndarray,
        target: np.ndarray,
        epochs: int,
        seed: int,
    ) -> TabularMLP:
        network = self._make_network(features.shape[1], seed)
        optimizer = torch.optim.AdamW(
            network.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
            eta_min=self.learning_rate * 0.05,
        )
        generator = torch.Generator().manual_seed(seed)
        batches = DataLoader(
            TensorDataset(
                torch.from_numpy(features),
                torch.from_numpy(target),
            ),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )
        for _ in range(epochs):
            network.train()
            for batch_features, batch_target in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(
                    network(batch_features),
                    batch_target,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()
        return network

    def fit(
        self,
        features: pd.DataFrame,
        target: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "TorchTabularRegressor":
        if len(features) < 10:
            raise ValueError("At least 10 rows are required to train the neural network")

        target_array = np.asarray(target, dtype=np.float32)
        fit_indices, stop_indices = make_grouped_cv_splits(
            features,
            pd.Series(target_array),
            folds=5,
            random_state=self.random_state,
            groups=groups,
        )[0]
        early_stopping_preprocessor = build_preprocessor(
            self.numeric_columns,
            self.categorical_columns,
            scale_numeric=True,
            dense_output=True,
        )
        fit_features = np.asarray(
            early_stopping_preprocessor.fit_transform(features.iloc[fit_indices]),
            dtype=np.float32,
        )
        stop_features = np.asarray(
            early_stopping_preprocessor.transform(features.iloc[stop_indices]),
            dtype=np.float32,
        )
        fit_target = target_array[fit_indices]
        stop_target = target_array[stop_indices]
        early_target_mean = float(fit_target.mean())
        early_target_scale = max(float(fit_target.std()), 1e-6)
        fit_target = (fit_target - early_target_mean) / early_target_scale
        stop_target = (stop_target - early_target_mean) / early_target_scale

        network = self._make_network(fit_features.shape[1], self.random_state)
        optimizer = torch.optim.AdamW(
            network.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.max_epochs,
            eta_min=self.learning_rate * 0.05,
        )
        generator = torch.Generator().manual_seed(self.random_state)
        batches = DataLoader(
            TensorDataset(
                torch.from_numpy(fit_features),
                torch.from_numpy(fit_target),
            ),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        best_loss = float("inf")
        best_epoch = 1
        epochs_without_improvement = 0
        for epoch in range(1, self.max_epochs + 1):
            network.train()
            for batch_features, batch_target in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(
                    network(batch_features),
                    batch_target,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
                optimizer.step()

            network.eval()
            with torch.no_grad():
                validation_loss = torch.nn.functional.mse_loss(
                    network(torch.from_numpy(stop_features)),
                    torch.from_numpy(stop_target),
                ).item()
            scheduler.step()

            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        self.preprocessor_ = build_preprocessor(
            self.numeric_columns,
            self.categorical_columns,
            scale_numeric=True,
            dense_output=True,
        )
        all_features = np.asarray(
            self.preprocessor_.fit_transform(features),
            dtype=np.float32,
        )
        self.target_mean_ = float(target_array.mean())
        self.target_scale_ = max(float(target_array.std()), 1e-6)
        self.best_epoch_ = best_epoch
        self.model_ = self._train(
            all_features,
            (target_array - self.target_mean_) / self.target_scale_,
            best_epoch,
            self.random_state + 1,
        )
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        transformed = np.asarray(
            self.preprocessor_.transform(features),
            dtype=np.float32,
        )
        self.model_.eval()
        with torch.no_grad():
            scaled_predictions = self.model_(torch.from_numpy(transformed)).numpy()
        return scaled_predictions * self.target_scale_ + self.target_mean_


def negative_rmsle_for_log_target(estimator, features, log_target) -> float:
    actual = np.expm1(log_target)
    predicted = np.clip(np.expm1(estimator.predict(features)), 0, MAX_HOURS)
    return -root_mean_squared_log_error(actual, predicted)


def prepare_catboost_features(
    features: pd.DataFrame,
    categorical_columns: list[str],
) -> pd.DataFrame:
    prepared = features.copy()
    for column in categorical_columns:
        prepared[column] = prepared[column].map(
            lambda value: str(value) if pd.notna(value) else "__missing__"
        )
    return prepared


def build_catboost_model(
    parameters: dict[str, float | int],
    categorical_columns: list[str],
    random_state: int,
) -> CatBoostRegressor:
    return CatBoostRegressor(
        **parameters,
        loss_function="RMSE",
        cat_features=categorical_columns,
        verbose=False,
        thread_count=4,
        allow_writing_files=False,
        random_seed=random_state,
    )


def build_hist_gradient_boosting_model(
    numeric_columns: list[str],
    categorical_columns: list[str],
    random_state: int,
) -> Pipeline:
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=10,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("categorical", categorical_pipeline, categorical_columns),
            ("numeric", "passthrough", numeric_columns),
        ],
        sparse_threshold=0,
    )
    return Pipeline(
        [
            ("preprocessing", preprocessor),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    learning_rate=0.05,
                    max_iter=250,
                    max_leaf_nodes=15,
                    min_samples_leaf=40,
                    l2_regularization=5.0,
                    early_stopping=False,
                    random_state=random_state,
                ),
            ),
        ]
    )


def tune_catboost(
    features: pd.DataFrame,
    target: pd.Series,
    categorical_columns: list[str],
    folds: int,
    search_iterations: int,
    random_state: int,
) -> tuple[float, dict[str, float | int]]:
    prepared_features = prepare_catboost_features(features, categorical_columns)
    cross_validation = make_grouped_cv_splits(
        features,
        target,
        folds,
        random_state,
    )
    parameter_samples = ParameterSampler(
        CATBOOST_PARAMETER_SPACE,
        n_iter=search_iterations,
        random_state=random_state,
    )
    best_score = float("inf")
    best_parameters = None
    for parameters in parameter_samples:
        fold_scores = []
        for fit_indices, validation_indices in cross_validation:
            model = build_catboost_model(
                parameters,
                categorical_columns,
                random_state,
            )
            model.fit(
                prepared_features.iloc[fit_indices],
                np.log1p(target.iloc[fit_indices]),
            )
            predictions = np.clip(
                np.expm1(model.predict(prepared_features.iloc[validation_indices])),
                0,
                MAX_HOURS,
            )
            fold_scores.append(
                root_mean_squared_log_error(
                    target.iloc[validation_indices],
                    predictions,
                )
            )
        mean_score = float(np.mean(fold_scores))
        if mean_score < best_score:
            best_score = mean_score
            best_parameters = parameters

    if best_parameters is None:
        raise RuntimeError("CatBoost parameter search did not evaluate any settings")
    return best_score, best_parameters


def load_training_data(
    train_path: Path,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
    if not train_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {train_path}")

    train = pd.read_csv(train_path)
    if TARGET not in train.columns:
        raise ValueError(f"{train_path} must contain a {TARGET!r} column")

    feature_columns = [
        column
        for column in train.columns
        if column not in LABEL_COLUMNS and column != ID_COLUMN
    ]
    features = train.loc[:, feature_columns].copy()
    target = pd.to_numeric(train[TARGET], errors="raise")
    if target.isna().any() or not np.isfinite(target.to_numpy()).all():
        raise ValueError(f"{TARGET!r} must contain only finite values")
    if (target < 0).any():
        raise ValueError(f"{TARGET!r} cannot contain negative values")

    categorical_columns = [
        column
        for column in feature_columns
        if is_object_dtype(features[column].dtype)
        or is_string_dtype(features[column].dtype)
        or is_bool_dtype(features[column].dtype)
    ]
    for column in categorical_columns:
        features[column] = features[column].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )
    numeric_columns = [
        column for column in feature_columns if column not in categorical_columns
    ]
    return features, target, feature_columns, numeric_columns, categorical_columns


def make_grouped_cv_splits(
    features: pd.DataFrame,
    target: pd.Series,
    folds: int,
    random_state: int,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if len(features) != len(target):
        raise ValueError("features and target must contain the same number of rows")
    if groups is None:
        groups = pd.util.hash_pandas_object(features, index=False).to_numpy()
    if len(groups) != len(features):
        raise ValueError("groups and features must contain the same number of rows")
    if len(np.unique(groups)) < folds:
        raise ValueError("There must be at least one distinct group per CV fold")
    quantile_bins = min(10, max(folds, len(target) // folds))
    target_strata = pd.qcut(
        np.log1p(target),
        q=quantile_bins,
        labels=False,
        duplicates="drop",
    )
    if target_strata.isna().any() or target_strata.nunique() < folds:
        raise ValueError(
            "Target values do not support the requested stratified CV folds"
        )
    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_state,
    )
    return list(splitter.split(features, target_strata, groups))


def cross_validate(
    train_path: Path,
    folds: int,
    search_iterations: int,
    random_state: int,
) -> tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[dict[str, float | int]],
    list[dict[str, float | int]],
    list[dict[str, float | int]],
]:
    features, target, _, numeric_columns, categorical_columns = load_training_data(
        train_path
    )

    cross_validation = make_grouped_cv_splits(
        features,
        target,
        folds,
        random_state,
    )
    baseline_scores = []
    xgboost_scores = []
    catboost_scores = []
    hist_gradient_boosting_scores = []
    blend_scores = []
    neural_scores = []
    xgboost_parameters = []
    catboost_parameters = []
    neural_parameters = []
    for fold_index, (train_indices, validation_indices) in enumerate(
        cross_validation
    ):
        fold_features = features.iloc[train_indices]
        fold_target = target.iloc[train_indices]
        validation_features = features.iloc[validation_indices]
        validation_target = target.iloc[validation_indices]

        baseline = build_model(
            numeric_columns,
            categorical_columns,
            ExtraTreesRegressor(
                n_estimators=600,
                min_samples_leaf=2,
                max_features=0.8,
                n_jobs=-1,
                random_state=random_state,
            ),
        )
        baseline.fit(fold_features, np.log1p(fold_target))
        baseline_predictions = np.clip(
            np.expm1(baseline.predict(validation_features)),
            0,
            MAX_HOURS,
        )
        baseline_scores.append(
            root_mean_squared_log_error(
                validation_target,
                baseline_predictions,
            )
        )

        xgboost_model = build_model(
            numeric_columns,
            categorical_columns,
            XGBRegressor(
                objective="reg:squarederror",
                eval_metric="rmse",
                tree_method="hist",
                n_jobs=1,
                random_state=random_state,
            ),
        )
        search = RandomizedSearchCV(
            estimator=xgboost_model,
            param_distributions=XGBOOST_PARAMETER_SPACE,
            n_iter=search_iterations,
            scoring=negative_rmsle_for_log_target,
            cv=make_grouped_cv_splits(
                fold_features,
                fold_target,
                3,
                random_state + fold_index,
            ),
            random_state=random_state + fold_index,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(fold_features, np.log1p(fold_target))
        tuned_predictions = np.clip(
            np.expm1(search.best_estimator_.predict(validation_features)),
            0,
            MAX_HOURS,
        )
        xgboost_scores.append(
            root_mean_squared_log_error(validation_target, tuned_predictions)
        )
        xgboost_parameters.append(
            {
                key.removeprefix("regressor__"): value
                for key, value in search.best_params_.items()
            }
        )

        _, catboost_params = tune_catboost(
            fold_features,
            fold_target,
            categorical_columns,
            folds=3,
            search_iterations=search_iterations,
            random_state=random_state + fold_index,
        )
        catboost_model = build_catboost_model(
            catboost_params,
            categorical_columns,
            random_state + fold_index,
        )
        prepared_fold_features = prepare_catboost_features(
            fold_features,
            categorical_columns,
        )
        prepared_validation_features = prepare_catboost_features(
            validation_features,
            categorical_columns,
        )
        catboost_model.fit(prepared_fold_features, np.log1p(fold_target))
        catboost_predictions = np.clip(
            np.expm1(catboost_model.predict(prepared_validation_features)),
            0,
            MAX_HOURS,
        )
        catboost_scores.append(
            root_mean_squared_log_error(validation_target, catboost_predictions)
        )
        catboost_parameters.append(catboost_params)

        hist_gradient_boosting = build_hist_gradient_boosting_model(
            numeric_columns,
            categorical_columns,
            random_state + fold_index,
        )
        hist_gradient_boosting.fit(fold_features, np.log1p(fold_target))
        hist_log_predictions = np.clip(
            hist_gradient_boosting.predict(validation_features),
            0,
            LOG_MAX_HOURS,
        )
        hist_predictions = np.expm1(hist_log_predictions)
        hist_gradient_boosting_scores.append(
            root_mean_squared_log_error(validation_target, hist_predictions)
        )
        blended_log_predictions = np.clip(
            CATBOOST_BLEND_WEIGHT * np.log1p(catboost_predictions)
            + (1 - CATBOOST_BLEND_WEIGHT) * hist_log_predictions,
            0,
            LOG_MAX_HOURS,
        )
        blended_predictions = np.expm1(blended_log_predictions)
        blend_scores.append(
            root_mean_squared_log_error(validation_target, blended_predictions)
        )

        neural_model = TorchTabularRegressor(
            numeric_columns,
            categorical_columns,
            random_state=random_state + fold_index,
        )
        neural_model.fit(fold_features, np.log1p(fold_target))
        neural_predictions = np.clip(
            np.expm1(neural_model.predict(validation_features)),
            0,
            MAX_HOURS,
        )
        neural_scores.append(
            root_mean_squared_log_error(validation_target, neural_predictions)
        )
        neural_parameters.append(
            {
                "hidden_size": neural_model.hidden_size,
                "residual_blocks": neural_model.residual_blocks,
                "dropout": neural_model.dropout,
                "learning_rate": neural_model.learning_rate,
                "weight_decay": neural_model.weight_decay,
                "batch_size": neural_model.batch_size,
                "best_epoch": neural_model.best_epoch_,
            }
        )

    return (
        baseline_scores,
        xgboost_scores,
        catboost_scores,
        hist_gradient_boosting_scores,
        blend_scores,
        neural_scores,
        xgboost_parameters,
        catboost_parameters,
        neural_parameters,
    )


def predict(
    train_path: Path,
    test_path: Path,
    output_path: Path,
    folds: int,
    search_iterations: int,
    random_state: int,
) -> tuple[float, dict[str, float | int]]:
    features, target, feature_columns, numeric_columns, categorical_columns = (
        load_training_data(train_path)
    )
    if not test_path.is_file():
        raise FileNotFoundError(
            f"Test CSV not found: {test_path}. Add test.csv or pass its location "
            "with --test."
        )

    test = pd.read_csv(test_path)
    if test.empty:
        raise ValueError(f"{test_path} contains no projects to predict")
    if ID_COLUMN not in test.columns:
        raise ValueError(f"{test_path} must contain a {ID_COLUMN!r} column")
    missing_columns = sorted(set(feature_columns) - set(test.columns))
    if missing_columns:
        raise ValueError(f"{test_path} is missing feature columns: {missing_columns}")

    test_features = test.loc[:, feature_columns].copy()
    prepared_features = prepare_catboost_features(features, categorical_columns)
    prepared_test_features = prepare_catboost_features(
        test_features,
        categorical_columns,
    )
    cv_rmsle, best_params = tune_catboost(
        features,
        target,
        categorical_columns,
        folds,
        search_iterations,
        random_state,
    )
    model = build_catboost_model(best_params, categorical_columns, random_state)
    model.fit(prepared_features, np.log1p(target))
    hist_gradient_boosting = build_hist_gradient_boosting_model(
        numeric_columns,
        categorical_columns,
        random_state,
    )
    hist_gradient_boosting.fit(features, np.log1p(target))
    cat_log_predictions = np.clip(
        model.predict(prepared_test_features),
        0,
        LOG_MAX_HOURS,
    )
    hist_log_predictions = np.clip(
        hist_gradient_boosting.predict(test_features),
        0,
        LOG_MAX_HOURS,
    )
    blended_log_predictions = np.clip(
        CATBOOST_BLEND_WEIGHT * cat_log_predictions
        + (1 - CATBOOST_BLEND_WEIGHT) * hist_log_predictions,
        0,
        LOG_MAX_HOURS,
    )
    predictions = np.clip(
        np.expm1(blended_log_predictions),
        0,
        MAX_HOURS,
    )
    result = pd.DataFrame({ID_COLUMN: test[ID_COLUMN], TARGET: predictions})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return cv_rmsle, best_params


def predict_cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate models on train.csv, or predict projects in test.csv."
        )
    )
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Generate predictions from an explicitly supplied test CSV.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run train-only cross-validation (the default).",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--search-iterations", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if args.predict and not args.evaluate:
        cv_rmsle, best_params = predict(
            args.train,
            args.test,
            args.output,
            args.folds,
            args.search_iterations,
            args.random_state,
        )
        print(f"CatBoost tuning-CV RMSLE (selection score): {cv_rmsle:.5f}")
        print(f"Selected CatBoost parameters: {best_params}")
        print(
            "Prediction blend in log space: "
            f"{CATBOOST_BLEND_WEIGHT:.0%} CatBoost / "
            f"{1 - CATBOOST_BLEND_WEIGHT:.0%} HistGB"
        )
        print(f"Wrote predictions to {args.output}")
        return

    (
        baseline_scores,
        xgboost_scores,
        catboost_scores,
        hist_gradient_boosting_scores,
        blend_scores,
        neural_scores,
        xgboost_parameters,
        catboost_parameters,
        neural_parameters,
    ) = cross_validate(
        args.train,
        args.folds,
        args.search_iterations,
        args.random_state,
    )
    for index, (
        baseline,
        xgboost,
        catboost,
        hist_gradient_boosting,
        blend,
        neural,
        xgb_params,
        cat_params,
        nn_params,
    ) in enumerate(
        zip(
            baseline_scores,
            xgboost_scores,
            catboost_scores,
            hist_gradient_boosting_scores,
            blend_scores,
            neural_scores,
            xgboost_parameters,
            catboost_parameters,
            neural_parameters,
        ),
        start=1,
    ):
        print(
            f"Fold {index}: Extra Trees RMSLE {baseline:.5f}; "
            f"XGBoost RMSLE {xgboost:.5f}; CatBoost RMSLE {catboost:.5f}; "
            f"HistGB RMSLE {hist_gradient_boosting:.5f}; "
            f"blend RMSLE {blend:.5f}; "
            f"PyTorch MLP RMSLE {neural:.5f}"
        )
        print(f"  XGBoost parameters: {xgb_params}")
        print(f"  CatBoost parameters: {cat_params}")
        print(f"  PyTorch MLP parameters: {nn_params}")
    baseline_mean = np.mean(baseline_scores)
    xgboost_mean = np.mean(xgboost_scores)
    catboost_mean = np.mean(catboost_scores)
    hist_gradient_boosting_mean = np.mean(hist_gradient_boosting_scores)
    blend_mean = np.mean(blend_scores)
    neural_mean = np.mean(neural_scores)
    print(f"Extra Trees mean RMSLE: {baseline_mean:.5f} +/- {np.std(baseline_scores):.5f}")
    print(f"XGBoost mean RMSLE: {xgboost_mean:.5f} +/- {np.std(xgboost_scores):.5f}")
    print(f"CatBoost mean RMSLE: {catboost_mean:.5f} +/- {np.std(catboost_scores):.5f}")
    print(
        "HistGB mean RMSLE: "
        f"{hist_gradient_boosting_mean:.5f} +/- "
        f"{np.std(hist_gradient_boosting_scores):.5f}"
    )
    print(f"Blend mean RMSLE: {blend_mean:.5f} +/- {np.std(blend_scores):.5f}")
    print(f"PyTorch MLP mean RMSLE: {neural_mean:.5f} +/- {np.std(neural_scores):.5f}")
    print(f"XGBoost improvement vs Extra Trees: {baseline_mean - xgboost_mean:.5f}")
    print(f"MLP improvement vs Extra Trees: {baseline_mean - neural_mean:.5f}")
    print(f"CatBoost improvement vs Extra Trees: {baseline_mean - catboost_mean:.5f}")
    print(f"Blend improvement vs Extra Trees: {baseline_mean - blend_mean:.5f}")



# Advanced duplicate-grouped modeling pipeline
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

# OOF error diagnostics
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

# Error segment analysis
TRAIN_PATH = Path("train.csv")
OOF_PATH = Path("oof_predictions.csv")
MIN_GROUP_SIZE = 30
SHRINKAGE = 60.0
MAX_LOG_OFFSET = 0.20

# CV split comparison
def compare_cv_splits_cli() -> None:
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


def advanced_pipeline_cli() -> None:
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

def analyze_errors_cli() -> None:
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

def analyze_error_segments_cli() -> None:
    train = pd.read_csv(TRAIN_PATH)
    oof = pd.read_csv(OOF_PATH)
    if train["project_id"].duplicated().any() or oof["project_id"].duplicated().any():
        raise ValueError("project_id must be unique in both files")
    data = oof.merge(
        train.drop(columns=["hours_spent", "log_hours", "hours_bucket"], errors="ignore"),
        on="project_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_train"),
    )
    if data.isna().all(axis=1).any():
        raise ValueError("Some OOF rows did not match a training project")

    data["log_target"] = np.log1p(data["hours_true"].clip(lower=0))
    data["log_prediction"] = np.log1p(data["hours_pred"].clip(lower=0))
    data["residual"] = data["log_target"] - data["log_prediction"]
    data["abs_error"] = data["residual"].abs()
    cutoff = data["abs_error"].quantile(0.90)
    data["worst_decile"] = data["abs_error"] >= cutoff
    base_top_rate = data["worst_decile"].mean()
    base_rmsle = np.sqrt(np.mean(data["residual"] ** 2))
    print(f"Rows: {len(data)}; pooled OOF RMSLE: {base_rmsle:.5f}")
    print(f"Worst-decile log-error threshold: {cutoff:.4f}; base rate: {base_top_rate:.1%}")

    feature_columns = [
        c for c in train.columns
        if c not in {"project_id", "hours_spent", "log_hours", "hours_bucket"}
    ]
    candidates: dict[str, pd.Series] = {}
    for col in feature_columns:
        values = data[col]
        if not is_numeric_dtype(values.dtype):
            groups = values.fillna("__MISSING__").astype(str)
        else:
            # Missingness is a meaningful feature for this dataset; retain it as a bin.
            groups = pd.Series("__MISSING__", index=data.index, dtype=object)
            present = values.notna()
            if present.sum() >= MIN_GROUP_SIZE:
                try:
                    bins = pd.qcut(values[present], q=5, duplicates="drop")
                    groups.loc[present] = bins.astype(str)
                except ValueError:
                    groups.loc[present] = "__CONSTANT__"
        candidates[col] = groups

    reports = []
    for col, groups in candidates.items():
        temp = pd.DataFrame({"group": groups, "worst": data["worst_decile"], "resid": data["residual"]})
        stats = temp.groupby("group", dropna=False, observed=True).agg(
            n=("worst", "size"),
            worst_rate=("worst", "mean"),
            mean_residual=("resid", "mean"),
            rmsle=("resid", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        )
        stats = stats[stats["n"] >= MIN_GROUP_SIZE]
        for group, row in stats.iterrows():
            reports.append({
                "feature": col,
                "group": str(group),
                "n": int(row["n"]),
                "worst_rate": float(row["worst_rate"]),
                "worst_lift": float(row["worst_rate"] / base_top_rate),
                "mean_log_residual": float(row["mean_residual"]),
                "group_rmsle": float(row["rmsle"]),
            })
    report = pd.DataFrame(reports)
    if report.empty:
        print("No feature groups met the minimum size.")
        return

    print("\nGroups most enriched for the worst 10% errors (n >= 30):")
    print(
        report.sort_values(["worst_lift", "n"], ascending=[False, False])
        .head(20)
        .to_string(index=False, formatters={"worst_rate": "{:.1%}".format,
                                            "worst_lift": "{:.2f}x".format,
                                            "mean_log_residual": "{:+.3f}".format,
                                            "group_rmsle": "{:.3f}".format})
    )

    # Cross-fit shrunken group offsets: each fold's correction is learned from
    # the other folds' OOF residuals and evaluated only on the held-out fold.
    adjustment_results = []
    for col, groups in candidates.items():
        adjusted = data["log_prediction"].to_numpy().copy()
        for fold in sorted(data["fold"].unique()):
            fit = data["fold"].to_numpy() != fold
            valid = ~fit
            fit_table = pd.DataFrame({
                "group": groups.to_numpy()[fit],
                "resid": data["residual"].to_numpy()[fit],
            }).groupby("group", dropna=False)["resid"].agg(["mean", "count"])
            usable = fit_table[fit_table["count"] >= MIN_GROUP_SIZE]
            offset_map = (usable["mean"] * usable["count"] /
                          (usable["count"] + SHRINKAGE)).to_dict()
            valid_groups = groups.to_numpy()[valid]
            offsets = np.array([offset_map.get(g, 0.0) for g in valid_groups])
            adjusted[valid] += np.clip(offsets, -MAX_LOG_OFFSET, MAX_LOG_OFFSET)
        adjusted = np.clip(adjusted, 0.0, np.log1p(140.7))
        fold_rmsles = []
        for fold in sorted(data["fold"].unique()):
            mask = data["fold"].to_numpy() == fold
            fold_rmsles.append(float(np.sqrt(np.mean(
                (data["log_target"].to_numpy()[mask] - adjusted[mask]) ** 2
            ))))
        score = float(np.sqrt(np.mean((data["log_target"].to_numpy() - adjusted) ** 2)))
        adjustment_results.append({
            "feature": col,
            "adjusted_rmsle": score,
            "delta": score - base_rmsle,
            "folds_improved": sum(
                fold_rmsles[i] < float(np.sqrt(np.mean(
                    data.loc[data["fold"] == fold, "residual"] ** 2
                )))
                for i, fold in enumerate(sorted(data["fold"].unique()))
            ),
            "fold_rmsles": ", ".join(f"{x:.4f}" for x in fold_rmsles),
        })
    adjustments = pd.DataFrame(adjustment_results).sort_values("delta")
    print("\nSingle-feature shrunken-offset screen (cross-fitted by saved OOF fold):")
    print(adjustments.head(15).to_string(index=False, formatters={
        "adjusted_rmsle": "{:.5f}".format,
        "delta": "{:+.5f}".format,
    }))
    print("\nScreening results are exploratory: many groups were checked. Confirm any candidate in nested CV before using it for test predictions.")

def main() -> None:
    """Run prediction by default, or choose an included analysis command."""
    import sys

    commands = {
        "advanced": advanced_pipeline_cli,
        "oof-errors": analyze_errors_cli,
        "error-segments": analyze_error_segments_cli,
        "compare-cv": compare_cv_splits_cli,
    }
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        command = sys.argv.pop(1)
        commands[command]()
        return
    predict_cli()


if __name__ == "__main__":
    main()
