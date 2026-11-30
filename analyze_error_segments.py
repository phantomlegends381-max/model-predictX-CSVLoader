"""Find feature groups associated with large OOF errors and test safe offsets."""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


TRAIN_PATH = Path("train.csv")
OOF_PATH = Path("oof_predictions.csv")
MIN_GROUP_SIZE = 30
SHRINKAGE = 60.0
MAX_LOG_OFFSET = 0.20


def main() -> None:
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


if __name__ == "__main__":
    main()
