import argparse
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tune CatBoost on train.csv and predict projects in test.csv."
        )
    )
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run nested cross-validation instead of generating predictions.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--search-iterations", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if not args.evaluate:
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


if __name__ == "__main__":
    main()
