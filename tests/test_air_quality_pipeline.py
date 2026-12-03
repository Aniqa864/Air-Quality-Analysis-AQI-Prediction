"""
Automated unit tests covering:
1. Open-Meteo API JSON response parsing, missing parameters, and future forecast filtering.
2. SQLite duplicate prevention on (city, timestamp).
3. US AQI categorisation boundaries.
4. Data preprocessing (deduplication, negative value handling, causal city-wise fill, feature engineering).
5. Chronological train/test split without timestamp overlap.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from src.api_integration import parse_open_meteo_response
from src.aqi_prediction import chronological_timestamp_split, chronological_valid_aqi_split
from src.database import load_records_from_db, save_records_to_db
from src.preprocessing import categorize_us_aqi, preprocess_dataframe


def test_parse_open_meteo_response_filters_future_and_handles_missing_param() -> None:
    """Verify JSON parsing extracts historical rows, handles missing fields, and excludes future hours."""
    payload = {
        "latitude": 28.625,
        "longitude": 77.25,
        "hourly": {
            "time": [
                "2026-12-01T22:00",
                "2026-12-01T23:00",
                "2026-12-02T00:00",
                "2026-12-02T01:00",  # Future relative to cutoff
            ],
            "pm2_5": [110.5, 120.0, 130.2, 140.0],
            "pm10": [180.0, 195.0, 210.0, 220.0],
            "carbon_monoxide": [900.0, 950.0, 1000.0, 1050.0],
            "nitrogen_dioxide": [45.0, 50.0, 55.0, 60.0],
            # Intentionally omit sulphur_dioxide to verify graceful missing-parameter handling
            "ozone": [25.0, 22.0, 20.0, 18.0],
            "us_aqi": [182.0, 188.0, 194.0, 200.0],
        },
    }
    cutoff = datetime(2026, 12, 2, 0, 0)

    df = parse_open_meteo_response(
        payload=payload,
        city="Delhi",
        latitude=28.6139,
        longitude=77.2090,
        retrieved_at="2026-12-02 00:10:00 IST",
        cutoff_time=cutoff,
    )

    assert len(df) == 3
    assert df["timestamp"].max() == "2026-12-02 00:00:00"
    assert df["sulphur_dioxide"].isna().all()
    assert (df["city"] == "Delhi").all()


@pytest.mark.parametrize(
    ("aqi_value", "expected"),
    [
        (0, "Good"),
        (50, "Good"),
        (51, "Moderate"),
        (100, "Moderate"),
        (101, "Unhealthy for Sensitive Groups"),
        (150, "Unhealthy for Sensitive Groups"),
        (151, "Unhealthy"),
        (200, "Unhealthy"),
        (201, "Very Unhealthy"),
        (300, "Very Unhealthy"),
        (301, "Hazardous"),
        (450, "Hazardous"),
        (500, "Hazardous"),
        (501, None),
        (-5, None),
        (float("nan"), None),
    ],
)
def test_us_aqi_categorisation(aqi_value: float, expected: str | None) -> None:
    """Verify US EPA AQI breakpoints across all six categories and invalid inputs."""
    assert categorize_us_aqi(aqi_value) == expected


def test_database_duplicate_prevention(tmp_path: Path) -> None:
    """Verify SQLite enforces uniqueness on (city, timestamp) across repeated saves."""
    db_file = tmp_path / "test_air_quality.db"
    sample = pd.DataFrame(
        [
            {
                "timestamp": "2026-11-01 10:00:00",
                "city": "Delhi",
                "latitude": 28.6139,
                "longitude": 77.2090,
                "pm2_5": 95.0,
                "pm10": 150.0,
                "carbon_monoxide": 800.0,
                "nitrogen_dioxide": 42.0,
                "sulphur_dioxide": 14.0,
                "ozone": 30.0,
                "us_aqi": 171.0,
                "data_source": "Open-Meteo",
                "retrieved_at": "2026-11-01 10:05:00",
            },
            {
                "timestamp": "2026-11-01 10:00:00",
                "city": "Mumbai",
                "latitude": 19.0760,
                "longitude": 72.8777,
                "pm2_5": 35.0,
                "pm10": 70.0,
                "carbon_monoxide": 400.0,
                "nitrogen_dioxide": 25.0,
                "sulphur_dioxide": 9.0,
                "ozone": 45.0,
                "us_aqi": 99.0,
                "data_source": "Open-Meteo",
                "retrieved_at": "2026-11-01 10:05:00",
            },
        ]
    )

    first = save_records_to_db(sample, db_path=db_file)
    second = save_records_to_db(sample, db_path=db_file)
    loaded = load_records_from_db(db_path=db_file)

    assert first["inserted"] == 2
    assert second["inserted"] == 0
    assert len(loaded) == 2


def test_preprocessing_deduplication_negative_handling_and_features() -> None:
    """Verify duplicate removal, negative concentration handling, non-fabrication of AQI, and temporal features."""
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2026-11-10 08:00:00",
                "city": "Bengaluru",
                "latitude": 12.9716,
                "longitude": 77.5946,
                "pm2_5": 22.0,
                "pm10": 45.0,
                "carbon_monoxide": 350.0,
                "nitrogen_dioxide": 18.0,
                "sulphur_dioxide": 5.0,
                "ozone": 40.0,
                "us_aqi": 72.0,
            },
            # Exact duplicate row (should be removed)
            {
                "timestamp": "2026-11-10 08:00:00",
                "city": "Bengaluru",
                "latitude": 12.9716,
                "longitude": 77.5946,
                "pm2_5": 22.0,
                "pm10": 45.0,
                "carbon_monoxide": 350.0,
                "nitrogen_dioxide": 18.0,
                "sulphur_dioxide": 5.0,
                "ozone": 40.0,
                "us_aqi": 72.0,
            },
            # Negative pm2_5 (invalid -> forward-filled causally from 08:00)
            {
                "timestamp": "2026-11-10 09:00:00",
                "city": "Bengaluru",
                "latitude": 12.9716,
                "longitude": 77.5946,
                "pm2_5": -10.0,
                "pm10": 48.0,
                "carbon_monoxide": 360.0,
                "nitrogen_dioxide": 20.0,
                "sulphur_dioxide": 5.5,
                "ozone": 42.0,
                "us_aqi": 75.0,
            },
            # Missing AQI target (must NOT be fabricated -> row dropped)
            {
                "timestamp": "2026-11-10 10:00:00",
                "city": "Bengaluru",
                "latitude": 12.9716,
                "longitude": 77.5946,
                "pm2_5": 25.0,
                "pm10": 50.0,
                "carbon_monoxide": 370.0,
                "nitrogen_dioxide": 21.0,
                "sulphur_dioxide": 6.0,
                "ozone": 44.0,
                "us_aqi": None,
            },
        ]
    )

    cleaned, summary = preprocess_dataframe(raw)

    assert summary["original_records"] == 4
    assert summary["duplicates_removed"] == 1
    assert summary["negative_values_replaced_with_na"] == 1
    assert summary["missing_aqi_targets_dropped"] == 1
    assert summary["final_records"] == 2
    assert cleaned.loc[1, "pm2_5"] == 22.0
    assert cleaned.loc[0, "season"] == "Post-Monsoon"
    assert cleaned.loc[0, "aqi_category"] == "Moderate"
    assert {"date", "year", "month", "month_name", "day", "hour", "day_of_week"}.issubset(cleaned.columns)


def test_preprocessing_flags_out_of_range_aqi_without_changing_source_values() -> None:
    """Keep source AQI values while flagging observations beyond the documented 0-500 range."""
    raw = pd.DataFrame(
        [
            {
                "timestamp": f"2026-11-10 {hour:02d}:00:00",
                "city": "Noida",
                "latitude": 28.5355,
                "longitude": 77.3910,
                "pm2_5": 200.0,
                "pm10": 1200.0,
                "carbon_monoxide": 300.0,
                "nitrogen_dioxide": 10.0,
                "sulphur_dioxide": 12.0,
                "ozone": 100.0,
                "us_aqi": aqi,
            }
            for hour, aqi in ((8, 500.0), (9, 1113.0))
        ]
    )

    cleaned, summary = preprocess_dataframe(raw)

    assert len(cleaned) == 2
    assert cleaned["us_aqi"].tolist() == [500.0, 1113.0]
    assert cleaned["aqi_out_of_documented_range"].tolist() == [False, True]
    assert cleaned["aqi_category"].iloc[0] == "Hazardous"
    assert pd.isna(cleaned["aqi_category"].iloc[1])
    assert summary["aqi_out_of_documented_range_records"] == 1
    assert summary["aqi_valid_records"] == 1
    assert raw["us_aqi"].tolist() == [500.0, 1113.0]


def test_chronological_split_keeps_same_timestamp_together() -> None:
    """Verify chronological split never places the same timestamp in both train and test sets."""
    rows = []
    for hour in range(10):
        ts = f"2026-11-01 {hour:02d}:00:00"
        for city in ("Delhi", "Mumbai"):
            rows.append({"timestamp": ts, "city": city, "us_aqi": 100 + hour})

    df = pd.DataFrame(rows)
    train_df, test_df, _ = chronological_timestamp_split(df, train_ratio=0.8)

    train_ts = set(train_df["timestamp"])
    test_ts = set(test_df["timestamp"])
    assert train_ts.isdisjoint(test_ts)
    assert len(train_df) == 16
    assert len(test_df) == 4


def test_valid_aqi_split_preserves_boundary_and_uses_valid_test_rows() -> None:
    """Exclude out-of-range training labels without changing the boundary or valid test set."""
    rows = []
    for hour in range(10):
        for city in ("Delhi", "Noida"):
            rows.append(
                {
                    "timestamp": f"2026-11-01 {hour:02d}:00:00",
                    "city": city,
                    "us_aqi": 600 if (hour == 1 and city == "Noida") else 100 + hour,
                }
            )

    frame = pd.DataFrame(rows)
    train_all, train_valid, test_valid, cutoff = chronological_valid_aqi_split(frame, train_ratio=0.8)

    assert cutoff == pd.Timestamp("2026-11-01 08:00:00")
    assert len(train_all) == 16
    assert len(train_valid) == 15
    assert len(test_valid) == 4
    assert (train_valid["us_aqi"] <= 500).all()
    assert (test_valid["us_aqi"] <= 500).all()
    assert set(train_valid["timestamp"]).isdisjoint(set(test_valid["timestamp"]))
