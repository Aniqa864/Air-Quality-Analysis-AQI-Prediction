"""
Data Preprocessing Module (Module 2 - Aniqa Sayeed).

Loads raw air quality records, standardises column names, validates timestamps
and numeric pollutant concentrations, removes duplicates, flags statistical outliers
without discarding real pollution episodes, applies causal city-wise missing-value
handling (without fabricating missing AQI targets or leaking future values), engineers
temporal/seasonal/US-AQI-category features, and saves cleaned_air_quality.csv.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_CSV_PATH,
    POLLUTANT_COLUMNS,
    POLLUTANT_UNITS,
    PREPROCESSING_SUMMARY_PATH,
    RAW_CSV_PATH,
    TARGET_COLUMN,
    ensure_directories,
    setup_logging,
)

logger = logging.getLogger("air_quality_project.preprocessing")

COLUMN_RENAME_MAP: Dict[str, str] = {
    "time": "timestamp",
    "pm25": "pm2_5",
    "co": "carbon_monoxide",
    "no2": "nitrogen_dioxide",
    "so2": "sulphur_dioxide",
    "o3": "ozone",
    "aqi": "us_aqi",
}


def categorize_us_aqi(aqi_value: float) -> str | None:
    """
    Map a numeric US AQI value to its official US EPA category label.

    Categories:
        0-50     -> Good
        51-100   -> Moderate
        101-150  -> Unhealthy for Sensitive Groups
        151-200  -> Unhealthy
        201-300  -> Very Unhealthy
        301-500 -> Hazardous
    """
    if pd.isna(aqi_value) or aqi_value < 0:
        return None
    if aqi_value > 500:
        return None
    if aqi_value <= 50:
        return "Good"
    if aqi_value <= 100:
        return "Moderate"
    if aqi_value <= 150:
        return "Unhealthy for Sensitive Groups"
    if aqi_value <= 200:
        return "Unhealthy"
    if aqi_value <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def get_indian_season(month: int) -> str:
    """Map calendar month (1-12) to standard Indian meteorological seasons."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase snake_case and apply canonical aliases."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower().replace(" ", "_") for col in cleaned.columns]
    cleaned = cleaned.rename(columns={k: v for k, v in COLUMN_RENAME_MAP.items() if k in cleaned.columns})
    return cleaned


def flag_iqr_outliers(df: pd.DataFrame, columns: list[str]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Flag statistical outliers per city using the 1.5 * IQR rule without deleting records.

    Genuine high-pollution spikes in Indian cities must be preserved for accurate analysis
    and modeling; this function adds a boolean `is_iqr_outlier` indicator and returns counts.
    """
    flagged_df = df.copy()
    outlier_mask = pd.Series(False, index=flagged_df.index)
    outlier_counts: Dict[str, int] = {}

    for col in columns:
        if col not in flagged_df.columns:
            continue
        col_outliers = pd.Series(False, index=flagged_df.index)
        for _, group in flagged_df.groupby("city"):
            series = group[col].dropna()
            if len(series) < 4:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            upper_bound = q3 + 1.5 * iqr
            lower_bound = max(0.0, q1 - 1.5 * iqr)
            col_outliers.loc[group.index] = (group[col] < lower_bound) | (group[col] > upper_bound)

        outlier_counts[col] = int(col_outliers.sum())
        outlier_mask = outlier_mask | col_outliers

    flagged_df["is_iqr_outlier"] = outlier_mask
    return flagged_df, outlier_counts


def preprocess_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run the full preprocessing pipeline on a raw DataFrame and return (cleaned_df, summary).
    """
    if raw_df.empty:
        raise ValueError("Cannot preprocess an empty dataset.")

    df = standardize_column_names(raw_df)
    original_records = int(len(df))

    numeric_cols = POLLUTANT_COLUMNS + [TARGET_COLUMN, "latitude", "longitude"]
    missing_before = {
        col: int(df[col].isna().sum()) for col in (POLLUTANT_COLUMNS + [TARGET_COLUMN]) if col in df.columns
    }

    # Parse timestamps and drop invalid/unparseable timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_timestamps = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp", "city"]).copy()

    # Ensure city is clean string
    df["city"] = df["city"].astype(str).str.strip()

    # Sort chronologically within each city before deduplication
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)

    # Remove duplicate (city, timestamp) records
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["city", "timestamp"], keep="last").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(df))

    # Convert pollutant and coordinate columns to numeric types
    invalid_numeric_values = 0
    negative_values_replaced = 0
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = np.nan
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        invalid_numeric_values += max(0, after_na - before_na)

    df["aqi_out_of_documented_range"] = df[TARGET_COLUMN].notna() & ~df[TARGET_COLUMN].between(0, 500)

    # Validate concentrations: pollutant concentrations and US AQI cannot be negative
    for col in POLLUTANT_COLUMNS + [TARGET_COLUMN]:
        neg_mask = df[col] < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            negative_values_replaced += neg_count
            df.loc[neg_mask, col] = np.nan

    # Do NOT fabricate missing AQI target values: remove rows with missing US AQI
    missing_aqi_rows = int(df[TARGET_COLUMN].isna().sum())
    if missing_aqi_rows > 0:
        logger.info("Dropping %d rows with missing '%s' target values.", missing_aqi_rows, TARGET_COLUMN)
        df = df.dropna(subset=[TARGET_COLUMN]).copy()

    # Causal missing-value handling per city (forward-fill only, limit=6 hours):
    # Strictly avoids leaking future observations into earlier rows.
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    for col in POLLUTANT_COLUMNS:
        if df[col].isna().any():
            df[col] = df.groupby("city", sort=False)[col].ffill(limit=6)

    # Drop any remaining rows where required pollutant features are still missing
    remaining_feature_na_rows = int(df[POLLUTANT_COLUMNS].isna().any(axis=1).sum())
    if remaining_feature_na_rows > 0:
        logger.info(
            "Dropping %d rows with unresolved missing pollutant features after causal city-wise fill.",
            remaining_feature_na_rows,
        )
        df = df.dropna(subset=POLLUTANT_COLUMNS).copy()

    # Identify statistical outliers without dropping real high-pollution episodes
    df, outlier_counts = flag_iqr_outliers(df, POLLUTANT_COLUMNS + [TARGET_COLUMN])

    # Engineer temporal, seasonal, and US AQI category features
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["year"] = df["timestamp"].dt.year.astype(int)
    df["month"] = df["timestamp"].dt.month.astype(int)
    df["month_name"] = df["timestamp"].dt.month_name()
    df["day"] = df["timestamp"].dt.day.astype(int)
    df["hour"] = df["timestamp"].dt.hour.astype(int)
    df["day_of_week"] = df["timestamp"].dt.day_name()
    df["season"] = df["month"].apply(get_indian_season)
    df["aqi_category"] = df[TARGET_COLUMN].apply(categorize_us_aqi)

    # Standardize timestamp back to clean ISO string for CSV/Power BI compatibility
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    missing_after = {
        col: int(df[col].isna().sum()) for col in (POLLUTANT_COLUMNS + [TARGET_COLUMN]) if col in df.columns
    }

    summary: Dict[str, Any] = {
        "original_records": original_records,
        "duplicates_removed": duplicates_removed,
        "invalid_timestamps_removed": invalid_timestamps,
        "invalid_numeric_coerced_to_na": invalid_numeric_values,
        "negative_values_replaced_with_na": negative_values_replaced,
        "aqi_out_of_documented_range_records": int(df["aqi_out_of_documented_range"].sum()),
        "aqi_valid_records": int((~df["aqi_out_of_documented_range"]).sum()),
        "missing_aqi_targets_dropped": missing_aqi_rows,
        "unresolved_feature_na_dropped": remaining_feature_na_rows,
        "invalid_records_handled_total": (
            invalid_timestamps
            + invalid_numeric_values
            + negative_values_replaced
            + missing_aqi_rows
            + remaining_feature_na_rows
        ),
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "iqr_outlier_flags_by_column": outlier_counts,
        "final_records": int(len(df)),
        "cities_count": int(df["city"].nunique()),
        "units_verified": POLLUTANT_UNITS,
    }
    return df, summary


def run_preprocessing(
    raw_csv_path: Path = RAW_CSV_PATH,
    cleaned_csv_path: Path = CLEANED_CSV_PATH,
    summary_path: Path = PREPROCESSING_SUMMARY_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load raw CSV, preprocess it, save cleaned CSV and JSON summary."""
    ensure_directories()
    if not raw_csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_csv_path}. Run API collection first."
        )

    raw_df = pd.read_csv(raw_csv_path)
    logger.info("Loaded raw dataset %s with shape %s", raw_csv_path, raw_df.shape)
    logger.info("Raw columns & dtypes:\n%s", raw_df.dtypes)

    cleaned_df, summary = preprocess_dataframe(raw_df)

    cleaned_csv_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_csv_path, index=False, encoding="utf-8")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Preprocessing complete: original=%d, duplicates_removed=%d, invalid_handled=%d, final=%d",
        summary["original_records"],
        summary["duplicates_removed"],
        summary["invalid_records_handled_total"],
        summary["final_records"],
    )
    logger.info("Saved cleaned dataset to %s", cleaned_csv_path)
    return cleaned_df, summary


def main() -> None:
    """CLI entrypoint for standalone data preprocessing."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Preprocess raw air quality CSV dataset.")
    parser.add_argument("--input", type=Path, default=RAW_CSV_PATH, help="Path to raw CSV.")
    parser.add_argument("--output", type=Path, default=CLEANED_CSV_PATH, help="Path to cleaned CSV.")
    args = parser.parse_args()

    cleaned_df, summary = run_preprocessing(raw_csv_path=args.input, cleaned_csv_path=args.output)
    print("Preprocessing Summary:")
    print(json.dumps(summary, indent=2))
    print(f"Cleaned shape: {cleaned_df.shape}")


if __name__ == "__main__":
    main()
