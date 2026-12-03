"""
AQI Prediction and Power BI Export Module (Modules 4 & 5 - Priya Pandey).

Trains a Random Forest Regression model to estimate US AQI from same-timestamp
pollutant concentrations (PM2.5, PM10, CO, NO2, SO2, O3). Uses a chronological
80:20 timestamp-grouped split so records sharing the same timestamp stay on the
same side of the split, preventing temporal data leakage.

Note: This is a concurrent AQI estimation model (estimating US AQI from pollutants
measured at the same timestamp), NOT a future AQI forecasting model.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    CLEANED_CSV_PATH,
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_PATH,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    POLLUTANT_DISPLAY_NAMES,
    POWERBI_DATASET_PATH,
    PREDICTED_CSV_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF,
    RF_N_ESTIMATORS,
    TARGET_COLUMN,
    TRAIN_SPLIT_RATIO,
    VISUALISATIONS_DIR,
    ensure_directories,
    setup_logging,
)
from src.preprocessing import categorize_us_aqi

logger = logging.getLogger("air_quality_project.ml")

ML_SUMMARY_PATH: Path = PROCESSED_DATA_DIR / "ml_summary.json"


def chronological_timestamp_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_SPLIT_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Split dataset chronologically into train and test subsets by unique timestamps.

    All cities sharing the exact same timestamp are placed on the same side of the split
    to prevent cross-city contemporaneous data leakage.
    """
    working = df.copy()
    working["timestamp_dt"] = pd.to_datetime(working["timestamp"])
    unique_timestamps = np.sort(working["timestamp_dt"].unique())

    if len(unique_timestamps) < 5:
        raise ValueError("Not enough unique timestamps to perform chronological train/test split.")

    split_idx = max(1, min(len(unique_timestamps) - 1, int(len(unique_timestamps) * train_ratio)))
    cutoff_ts = pd.Timestamp(unique_timestamps[split_idx])

    train_df = working[working["timestamp_dt"] < cutoff_ts].copy()
    test_df = working[working["timestamp_dt"] >= cutoff_ts].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Chronological split produced an empty train or test subset.")

    overlap = set(train_df["timestamp_dt"]).intersection(set(test_df["timestamp_dt"]))
    if overlap:
        raise AssertionError(f"Timestamp overlap detected across train/test split: {len(overlap)}")

    return train_df, test_df, cutoff_ts


def chronological_valid_aqi_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_SPLIT_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Keep the chronological boundary fixed while filtering AQI outside 0-500."""
    train_all_df, test_all_df, cutoff_ts = chronological_timestamp_split(df, train_ratio)
    valid_train_df = train_all_df.loc[train_all_df[TARGET_COLUMN].between(0, 500)].copy()
    valid_test_df = test_all_df.loc[test_all_df[TARGET_COLUMN].between(0, 500)].copy()
    if valid_train_df.empty or valid_test_df.empty:
        raise ValueError("AQI range filtering produced an empty train or test subset.")
    return train_all_df, valid_train_df, valid_test_df, cutoff_ts


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard regression metrics: R2, RMSE, and MAE."""
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"r2_score": round(r2, 4), "rmse": round(rmse, 4), "mae": round(mae, 4)}


def _save_fig(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Saved ML evaluation chart: %s", path)
    return path


def _plot_actual_vs_predicted_scatter(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    metrics: Dict[str, float],
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(y_test, y_pred, alpha=0.35, s=18, color="#006D77", edgecolor="none", label="Test Samples")
    min_val = float(min(np.min(y_test), np.min(y_pred)))
    max_val = float(max(np.max(y_test), np.max(y_pred)))
    ax.plot([min_val, max_val], [min_val, max_val], color="#D9381E", linestyle="--", linewidth=2, label="Ideal Fit (y = x)")

    text_box = (
        f"R² Score: {metrics['r2_score']:.4f}\n"
        f"RMSE: {metrics['rmse']:.2f}\n"
        f"MAE: {metrics['mae']:.2f}"
    )
    ax.text(
        0.05,
        0.95,
        text_box,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8F9FA", "edgecolor": "#006D77"},
    )
    ax.set_title("15. Actual US AQI vs Predicted US AQI (Unseen Test Set)")
    ax.set_xlabel("Actual US AQI")
    ax.set_ylabel("Predicted US AQI (Random Forest)")
    ax.legend(loc="lower right")
    return _save_fig(fig, output_dir, "15_actual_vs_predicted_scatter.png")


def _plot_actual_vs_predicted_over_time(test_pred_df: pd.DataFrame, output_dir: Path) -> Path:
    daily_cmp = (
        test_pred_df.groupby("date")[["actual_aqi", "predicted_aqi"]]
        .mean()
        .reset_index()
    )
    daily_cmp["date_dt"] = pd.to_datetime(daily_cmp["date"])
    daily_cmp = daily_cmp.sort_values("date_dt")

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(daily_cmp["date_dt"], daily_cmp["actual_aqi"], label="Actual Mean US AQI", color="#1D3557", linewidth=2.2)
    ax.plot(
        daily_cmp["date_dt"],
        daily_cmp["predicted_aqi"],
        label="Predicted Mean US AQI (RF)",
        color="#E76F51",
        linestyle="--",
        linewidth=2.2,
    )
    ax.set_title("16. Actual vs Predicted Daily Mean US AQI Over Time (Test Period)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean US AQI")
    ax.legend()
    fig.autofmt_xdate()
    return _save_fig(fig, output_dir, "16_actual_vs_predicted_over_time.png")


def _plot_feature_importance(importance_df: pd.DataFrame, output_dir: Path) -> Path:
    ordered = importance_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.barh(ordered["display_name"], ordered["importance_pct"], color="#006D77", edgecolor="#003B46")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, ordered["importance_pct"].max() * 1.18)
    ax.set_title("17. Random Forest Feature Importance for US AQI Estimation")
    ax.set_xlabel("Relative Importance (%)")
    ax.set_ylabel("Pollutant Feature")
    return _save_fig(fig, output_dir, "17_feature_importance.png")


def _plot_residual_distribution(residuals: np.ndarray, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.histplot(residuals, bins=40, kde=True, color="#457B9D", ax=ax)
    ax.axvline(0.0, color="#D9381E", linestyle="--", linewidth=1.8, label="Zero Error")
    ax.axvline(float(np.mean(residuals)), color="#E6B800", linestyle="-.", linewidth=1.6, label=f"Mean Residual: {np.mean(residuals):.2f}")
    ax.set_title("18. Prediction Residual Distribution (Actual - Predicted US AQI)")
    ax.set_xlabel("Residual (Actual - Predicted US AQI)")
    ax.set_ylabel("Frequency")
    ax.legend()
    return _save_fig(fig, output_dir, "18_residual_distribution.png")


def _plot_model_comparison(metrics_df: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    r2_colors = ["#8D99AE", "#457B9D", "#006D77"][: len(metrics_df)]
    rmse_colors = ["#D9381E", "#F4A261", "#2E8B57"][: len(metrics_df)]

    sns.barplot(
        data=metrics_df,
        x="model_name",
        y="r2_score",
        hue="model_name",
        palette=r2_colors,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("R² Score (Higher is Better)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("R² Score")
    axes[0].set_ylim(min(0.0, float(metrics_df["r2_score"].min()) - 0.1), 1.08)
    for p in axes[0].patches:
        axes[0].annotate(
            f"{p.get_height():.3f}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(
        data=metrics_df,
        x="model_name",
        y="rmse",
        hue="model_name",
        palette=rmse_colors,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("RMSE (Lower is Better)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("RMSE (US AQI units)")
    for p in axes[1].patches:
        axes[1].annotate(
            f"{p.get_height():.2f}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].tick_params(axis="x", rotation=15)

    fig.suptitle("19. Model Performance Comparison on Chronological Test Set", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, output_dir, "19_model_performance_comparison.png")


def export_powerbi_datasets(
    cleaned_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    powerbi_path: Path = POWERBI_DATASET_PATH,
    metrics_path: Path = MODEL_METRICS_PATH,
    importance_path: Path = FEATURE_IMPORTANCE_PATH,
) -> None:
    """
    Export Power BI-ready datasets:
    1. power_bi_dataset.csv (full cleaned historical records + test predictions joined where available)
    2. model_metrics.csv (evaluation metrics for Random Forest and baselines)
    3. feature_importance.csv (pollutant feature importance table)
    """
    powerbi_path.parent.mkdir(parents=True, exist_ok=True)

    # Merge test-set predictions onto cleaned dataset by (city, timestamp) for unified Power BI reporting
    pred_lookup = predicted_df[
        ["city", "timestamp", "predicted_aqi", "prediction_error", "absolute_error"]
    ].copy()
    pred_lookup["is_test_set"] = True

    pbi_df = cleaned_df.merge(pred_lookup, on=["city", "timestamp"], how="left")
    pbi_df["is_test_set"] = pbi_df["is_test_set"].fillna(False)
    pbi_df["actual_aqi"] = pbi_df[TARGET_COLUMN]

    pbi_df.to_csv(powerbi_path, index=False, encoding="utf-8")
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8")
    importance_df.to_csv(importance_path, index=False, encoding="utf-8")

    logger.info(
        "Exported Power BI datasets: %s (%d rows), %s, %s",
        powerbi_path,
        len(pbi_df),
        metrics_path,
        importance_path,
    )


def train_and_evaluate(
    cleaned_csv_path: Path = CLEANED_CSV_PATH,
    model_path: Path = MODEL_PATH,
    predicted_csv_path: Path = PREDICTED_CSV_PATH,
    visualisations_dir: Path = VISUALISATIONS_DIR,
    summary_path: Path = ML_SUMMARY_PATH,
) -> Dict[str, Any]:
    """Train Random Forest & baseline models, evaluate on unseen chronological test data, and export artifacts."""
    ensure_directories()
    if not cleaned_csv_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {cleaned_csv_path}. Run preprocessing first.")

    df = pd.read_csv(cleaned_csv_path)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150, "savefig.dpi": 300})

    train_all_df, train_df, test_df, cutoff_ts = chronological_valid_aqi_split(
        df,
        train_ratio=TRAIN_SPLIT_RATIO,
    )

    X_train = train_df[FEATURE_COLUMNS].values
    y_train = train_df[TARGET_COLUMN].values
    X_test = test_df[FEATURE_COLUMNS].values
    y_test = test_df[TARGET_COLUMN].values

    # Baseline 1: Mean Dummy Regressor
    dummy_model = DummyRegressor(strategy="mean")
    dummy_model.fit(X_train, y_train)
    dummy_pred = dummy_model.predict(X_test)
    dummy_metrics = evaluate_predictions(y_test, dummy_pred)

    # Baseline 2: Multiple Linear Regression
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    linear_pred = linear_model.predict(X_test)
    linear_metrics = evaluate_predictions(y_test, linear_pred)

    # Sensitivity comparison: retain flagged targets in training, score on valid test rows.
    rf_with_flagged = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_with_flagged.fit(train_all_df[FEATURE_COLUMNS].values, train_all_df[TARGET_COLUMN].values)
    flagged_train_pred = rf_with_flagged.predict(X_test)
    flagged_train_metrics = evaluate_predictions(y_test, flagged_train_pred)

    # Primary Model: Random Forest Regressor trained only on documented-range AQI.
    rf_model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_metrics = evaluate_predictions(y_test, rf_pred)

    # Persist trained Random Forest model with metadata
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": rf_model,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "random_state": RANDOM_STATE,
            "train_cutoff_timestamp": str(cutoff_ts),
            "out_of_documented_range_training_records_excluded": int(len(train_all_df) - len(train_df)),
        },
        model_path,
    )
    logger.info("Saved trained Random Forest model to %s", model_path)

    # Build metrics table
    metrics_rows = [
        {"model_name": "Mean Baseline (Dummy)", **dummy_metrics, "is_primary": False},
        {"model_name": "Linear Regression Baseline", **linear_metrics, "is_primary": False},
        {"model_name": "Random Forest Regressor", **rf_metrics, "is_primary": True},
    ]
    metrics_df = pd.DataFrame(metrics_rows)

    # Build feature importance table
    importances = rf_model.feature_importances_
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "display_name": [POLLUTANT_DISPLAY_NAMES[f] for f in FEATURE_COLUMNS],
            "importance": np.round(importances, 6),
            "importance_pct": np.round(importances * 100.0, 2),
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    # Build test-set predictions DataFrame
    pred_df = test_df.drop(columns=["timestamp_dt"], errors="ignore").copy()
    pred_df["actual_aqi"] = np.round(y_test, 2)
    pred_df["predicted_aqi"] = np.round(rf_pred, 2)
    pred_df["predicted_category"] = pred_df["predicted_aqi"].apply(categorize_us_aqi)
    pred_df["prediction_error"] = np.round(pred_df["actual_aqi"] - pred_df["predicted_aqi"], 2)
    pred_df["absolute_error"] = np.round(np.abs(pred_df["prediction_error"]), 2)

    predicted_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(predicted_csv_path, index=False, encoding="utf-8")
    logger.info("Saved test-set predictions (%d rows) to %s", len(pred_df), predicted_csv_path)

    # Export Power BI datasets
    export_powerbi_datasets(
        cleaned_df=df,
        predicted_df=pred_df,
        metrics_df=metrics_df,
        importance_df=importance_df,
    )

    # Generate 5 evaluation visualisations
    residuals = y_test - rf_pred
    charts = [
        str(_plot_actual_vs_predicted_scatter(y_test, rf_pred, rf_metrics, visualisations_dir)),
        str(_plot_actual_vs_predicted_over_time(pred_df, visualisations_dir)),
        str(_plot_feature_importance(importance_df, visualisations_dir)),
        str(_plot_residual_distribution(residuals, visualisations_dir)),
        str(_plot_model_comparison(metrics_df, visualisations_dir)),
    ]

    ml_summary: Dict[str, Any] = {
        "train_records": int(len(train_df)),
        "train_records_before_aqi_filter": int(len(train_all_df)),
        "out_of_documented_range_training_records_excluded": int(len(train_all_df) - len(train_df)),
        "test_records": int(len(test_df)),
        "test_records_out_of_documented_range_excluded": int(len(df) - len(train_all_df) - len(test_df)),
        "train_period": {
            "start": str(train_df["timestamp_dt"].min()),
            "end": str(train_df["timestamp_dt"].max()),
        },
        "test_period": {
            "start": str(test_df["timestamp_dt"].min()),
            "end": str(test_df["timestamp_dt"].max()),
        },
        "split_cutoff_timestamp": str(cutoff_ts),
        "model_comparison": metrics_rows,
        "random_forest_metrics": rf_metrics,
        "aqi_range_sensitivity": {
            "documented_aqi_range": {"minimum": 0, "maximum": 500},
            "split_cutoff_timestamp": str(cutoff_ts),
            "common_valid_test_records": int(len(test_df)),
            "with_flagged_training_records": {
                "train_records": int(len(train_all_df)),
                "flagged_training_records": int(len(train_all_df) - len(train_df)),
                "metrics": flagged_train_metrics,
            },
            "excluding_flagged_training_records": {
                "train_records": int(len(train_df)),
                "flagged_training_records": 0,
                "metrics": rf_metrics,
            },
        },
        "feature_importance": importance_df.to_dict(orient="records"),
        "ml_charts_generated": charts,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(ml_summary, f, indent=2)

    logger.info(
        "Model training complete | RF R2=%.4f | RMSE=%.4f | MAE=%.4f",
        rf_metrics["r2_score"],
        rf_metrics["rmse"],
        rf_metrics["mae"],
    )
    return ml_summary


def main() -> None:
    """CLI entrypoint for standalone ML training and evaluation."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Train Random Forest model to estimate US AQI.")
    parser.add_argument("--input", type=Path, default=CLEANED_CSV_PATH, help="Path to cleaned CSV.")
    args = parser.parse_args()

    summary = train_and_evaluate(cleaned_csv_path=args.input)
    print("Model Comparison:")
    print(pd.DataFrame(summary["model_comparison"]).to_string(index=False))
    print("\nFeature Importance:")
    print(pd.DataFrame(summary["feature_importance"])[["display_name", "importance_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
