"""
Main End-to-End Pipeline Orchestrator for Air Quality Analysis and AQI Prediction.

Executes all project stages in sequence:
1. API data collection (Open-Meteo Air Quality API) & SQLite/CSV storage
2. Data preprocessing & feature engineering
3. Exploratory data analysis & visualisation export
4. Random Forest Regression training, evaluation & prediction export
5. Power BI dataset export & final execution summary

Also supports running individual stages via CLI flags so each team member can
test and demonstrate their assigned module independently.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.analysis import run_exploratory_analysis
from src.api_integration import collect_air_quality_data
from src.aqi_prediction import train_and_evaluate
from src.config import (
    CLEANED_CSV_PATH,
    DB_PATH,
    DEFAULT_HISTORY_DAYS,
    MODEL_PATH,
    POWERBI_DATASET_PATH,
    PREDICTED_CSV_PATH,
    RAW_CSV_PATH,
    VISUALISATIONS_DIR,
    ensure_directories,
    setup_logging,
)
from src.preprocessing import run_preprocessing


def parse_args() -> argparse.Namespace:
    """Parse command-line options for full or modular pipeline execution."""
    parser = argparse.ArgumentParser(
        description="Air Quality Analysis and US AQI Prediction Pipeline (Python + Power BI)."
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Run only Module 1: API data collection and SQLite/CSV storage.",
    )
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Run only Module 2: Data preprocessing on existing raw data.",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Run only Module 3: Exploratory data analysis and chart generation.",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Run only Modules 4 & 5: Model training, evaluation, and Power BI exports.",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Run preprocessing, EDA, and ML using existing raw_air_quality.csv without calling the API.",
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Re-fetch the full historical date range instead of incremental API refresh.",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=DEFAULT_HISTORY_DAYS,
        help=f"Historical days to retrieve from Open-Meteo (default: {DEFAULT_HISTORY_DAYS}).",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the requested pipeline stages and print a clear execution summary."""
    ensure_directories()
    logger = setup_logging()
    args = parse_args()

    single_stage_flags = [
        args.collect_only,
        args.preprocess_only,
        args.analyze_only,
        args.train_only,
    ]
    if sum(bool(flag) for flag in single_stage_flags) > 1:
        print("Error: Please specify at most one '*-only' stage flag.", file=sys.stderr)
        return 1

    start_time = time.perf_counter()
    print("=" * 72)
    print("  AIR QUALITY ANALYSIS AND US AQI PREDICTION PIPELINE")
    print("=" * 72)

    raw_df = None
    prep_summary = None
    eda_summary = None
    ml_summary = None

    # Stage 1: API Collection & Storage
    if args.collect_only or (not any(single_stage_flags) and not args.skip_fetch):
        print("\n[1/4] Collecting air quality data from Open-Meteo API...")
        raw_df = collect_air_quality_data(
            history_days=args.history_days,
            full_refresh=args.full_refresh,
        )
        print(f"      -> Raw records available: {len(raw_df):,} ({RAW_CSV_PATH})")

    # Stage 2: Data Preprocessing
    if args.preprocess_only or not any(single_stage_flags):
        print("\n[2/4] Preprocessing dataset and engineering temporal/AQI features...")
        cleaned_df, prep_summary = run_preprocessing()
        print(
            f"      -> Cleaned records: {prep_summary['final_records']:,} "
            f"(duplicates removed: {prep_summary['duplicates_removed']}, "
            f"invalid handled: {prep_summary['invalid_records_handled_total']})"
        )

    # Stage 3: Exploratory Data Analysis
    if args.analyze_only or not any(single_stage_flags):
        print("\n[3/4] Running Exploratory Data Analysis & saving visualisations...")
        eda_summary = run_exploratory_analysis()
        print(
            f"      -> Saved {eda_summary['charts_generated_count']} EDA charts in {VISUALISATIONS_DIR}"
        )

    # Stage 4: ML Training, Evaluation & Power BI Export
    if args.train_only or not any(single_stage_flags):
        print("\n[4/4] Training Random Forest Regressor & exporting Power BI datasets...")
        ml_summary = train_and_evaluate()
        rf = ml_summary["random_forest_metrics"]
        print(
            f"      -> Random Forest Test Performance: "
            f"R² = {rf['r2_score']:.4f} | RMSE = {rf['rmse']:.4f} | MAE = {rf['mae']:.4f}"
        )

    elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 72)
    print("  PIPELINE EXECUTION SUMMARY")
    print("=" * 72)
    print(f"Elapsed Time         : {elapsed:.2f}s")
    if raw_df is not None:
        print(f"SQLite Database      : {DB_PATH} ({len(raw_df):,} records)")
    if prep_summary is not None:
        print(f"Cleaned Dataset      : {CLEANED_CSV_PATH} ({prep_summary['final_records']:,} records)")
    if eda_summary is not None:
        print(
            f"Most Polluted City   : {eda_summary['most_polluted_city']['city']} "
            f"(Mean US AQI: {eda_summary['most_polluted_city']['mean_us_aqi']:.2f})"
        )
        print(
            f"Least Polluted City  : {eda_summary['least_polluted_city']['city']} "
            f"(Mean US AQI: {eda_summary['least_polluted_city']['mean_us_aqi']:.2f})"
        )
    if ml_summary is not None:
        rf = ml_summary["random_forest_metrics"]
        print(f"Trained Model        : {MODEL_PATH}")
        print(f"Predictions CSV      : {PREDICTED_CSV_PATH} ({ml_summary['test_records']:,} test rows)")
        print(f"Power BI Dataset     : {POWERBI_DATASET_PATH}")
        print(f"RF Evaluation        : R²={rf['r2_score']:.4f}, RMSE={rf['rmse']:.4f}, MAE={rf['mae']:.4f}")
    print("=" * 72)

    logger.info("Pipeline completed successfully in %.2fs.", elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
