"""
Central configuration module for the Air Quality Analysis and AQI Prediction project.

Stores directory/file paths (using pathlib), API endpoints, Indian city coordinates,
pollutant metadata, US AQI category definitions, and machine learning hyperparameters.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project Paths (relative to repository root using pathlib)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
PREDICTIONS_DATA_DIR: Path = DATA_DIR / "predictions"

MODELS_DIR: Path = PROJECT_ROOT / "models"
DATABASE_DIR: Path = PROJECT_ROOT / "database"
VISUALISATIONS_DIR: Path = PROJECT_ROOT / "visualisations"
DASHBOARD_DIR: Path = PROJECT_ROOT / "dashboard"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
TESTS_DIR: Path = PROJECT_ROOT / "tests"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

RAW_CSV_PATH: Path = RAW_DATA_DIR / "raw_air_quality.csv"
CLEANED_CSV_PATH: Path = PROCESSED_DATA_DIR / "cleaned_air_quality.csv"
PREDICTED_CSV_PATH: Path = PREDICTIONS_DATA_DIR / "predicted_aqi.csv"
PREPROCESSING_SUMMARY_PATH: Path = PROCESSED_DATA_DIR / "preprocessing_summary.json"

DB_PATH: Path = DATABASE_DIR / "air_quality.db"
MODEL_PATH: Path = MODELS_DIR / "random_forest_model.pkl"

POWERBI_DATASET_PATH: Path = DASHBOARD_DIR / "power_bi_dataset.csv"
MODEL_METRICS_PATH: Path = DASHBOARD_DIR / "model_metrics.csv"
FEATURE_IMPORTANCE_PATH: Path = DASHBOARD_DIR / "feature_importance.csv"
LOG_FILE_PATH: Path = LOGS_DIR / "air_quality_pipeline.log"

REQUIRED_DIRECTORIES: List[Path] = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    PREDICTIONS_DATA_DIR,
    MODELS_DIR,
    DATABASE_DIR,
    VISUALISATIONS_DIR,
    DASHBOARD_DIR,
    NOTEBOOKS_DIR,
    TESTS_DIR,
    LOGS_DIR,
]


def ensure_directories() -> None:
    """Create all required project directories if they do not already exist."""
    for directory in REQUIRED_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure console and file logging for the pipeline."""
    ensure_directories()
    logger = logging.getLogger("air_quality_project")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


# ---------------------------------------------------------------------------
# Open-Meteo Air Quality API Configuration
# ---------------------------------------------------------------------------
API_URL: str = "https://air-quality-api.open-meteo.com/v1/air-quality"
DATA_SOURCE_NAME: str = (
    "Open-Meteo Air Quality API (Model-based CAMS atmospheric composition; not CPCB station data)"
)
TIMEZONE: str = "Asia/Kolkata"
DEFAULT_HISTORY_DAYS: int = 120
REQUEST_TIMEOUT_SECONDS: int = 30
MAX_RETRIES: int = 3
RETRY_BACKOFF_SECONDS: float = 2.0
CITY_REQUEST_DELAY_SECONDS: float = 0.4

HOURLY_API_PARAMETERS: List[str] = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "us_aqi",
]

# Open-Meteo returns all 6 pollutant concentrations in micrograms per cubic metre (µg/m³)
# and US AQI on the dimensionless US EPA AQI scale.
POLLUTANT_UNITS: Dict[str, str] = {
    "pm2_5": "µg/m³",
    "pm10": "µg/m³",
    "carbon_monoxide": "µg/m³",
    "nitrogen_dioxide": "µg/m³",
    "sulphur_dioxide": "µg/m³",
    "ozone": "µg/m³",
    "us_aqi": "US AQI",
}

POLLUTANT_DISPLAY_NAMES: Dict[str, str] = {
    "pm2_5": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "carbon_monoxide": "CO (µg/m³)",
    "nitrogen_dioxide": "NO₂ (µg/m³)",
    "sulphur_dioxide": "SO₂ (µg/m³)",
    "ozone": "O₃ (µg/m³)",
    "us_aqi": "US AQI",
}

# Indian cities and their geographical coordinates (latitude, longitude).
# Additional cities can be appended here without modifying the pipeline code.
CITIES: Dict[str, Dict[str, float]] = {
    "Delhi": {"latitude": 28.6139, "longitude": 77.2090},
    "Noida": {"latitude": 28.5355, "longitude": 77.3910},
    "Mumbai": {"latitude": 19.0760, "longitude": 72.8777},
    "Kolkata": {"latitude": 22.5726, "longitude": 88.3639},
    "Bengaluru": {"latitude": 12.9716, "longitude": 77.5946},
    "Hyderabad": {"latitude": 17.3850, "longitude": 78.4867},
    "Chennai": {"latitude": 13.0827, "longitude": 80.2707},
    "Pune": {"latitude": 18.5204, "longitude": 73.8567},
}

# ---------------------------------------------------------------------------
# Pollutant & US AQI Definitions
# ---------------------------------------------------------------------------
POLLUTANT_COLUMNS: List[str] = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]

TARGET_COLUMN: str = "us_aqi"

# Standard US EPA AQI breakpoints: (min_inclusive, max_inclusive, category_label, hex_color)
US_AQI_CATEGORIES: List[Tuple[float, float, str, str]] = [
    (0.0, 50.0, "Good", "#00E400"),
    (50.0, 100.0, "Moderate", "#FFFF00"),
    (100.0, 150.0, "Unhealthy for Sensitive Groups", "#FF7E00"),
    (150.0, 200.0, "Unhealthy", "#FF0000"),
    (200.0, 300.0, "Very Unhealthy", "#8F3F97"),
    (300.0, float("inf"), "Hazardous", "#7E0023"),
]

AQI_CATEGORY_ORDER: List[str] = [
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Unhealthy",
    "Very Unhealthy",
    "Hazardous",
]

AQI_CATEGORY_COLORS: Dict[str, str] = {
    "Good": "#2E8B57",
    "Moderate": "#E6B800",
    "Unhealthy for Sensitive Groups": "#FF7E00",
    "Unhealthy": "#D9381E",
    "Very Unhealthy": "#8F3F97",
    "Hazardous": "#7E0023",
}

# ---------------------------------------------------------------------------
# Machine Learning Settings
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: List[str] = POLLUTANT_COLUMNS.copy()
RANDOM_STATE: int = 42
TRAIN_SPLIT_RATIO: float = 0.80
RF_N_ESTIMATORS: int = 200
RF_MAX_DEPTH: int | None = 20
RF_MIN_SAMPLES_LEAF: int = 2
