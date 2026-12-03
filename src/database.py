"""
SQLite persistence module for historical air quality records.

Provides schema initialization, deduplicated upserts on (city, timestamp),
metadata tracking (source and retrieval timestamp), and query helpers.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import DB_PATH, ensure_directories

logger = logging.getLogger("air_quality_project.database")

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS air_quality (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    city TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    pm2_5 REAL,
    pm10 REAL,
    carbon_monoxide REAL,
    nitrogen_dioxide REAL,
    sulphur_dioxide REAL,
    ozone REAL,
    us_aqi REAL,
    data_source TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    UNIQUE(city, timestamp)
);
"""

CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_air_quality_city_time
ON air_quality (city, timestamp);
"""


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection after ensuring the parent directory exists."""
    ensure_directories()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def initialize_database(db_path: Path = DB_PATH) -> None:
    """Create the air_quality table and index if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(CREATE_INDEX_SQL)
        conn.commit()
    logger.info("Initialized SQLite database at %s", db_path)


def get_latest_timestamps_by_city(db_path: Path = DB_PATH) -> dict[str, str]:
    """Return the most recent stored timestamp for each city to support incremental updates."""
    if not db_path.exists():
        return {}
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT city, MAX(timestamp) FROM air_quality GROUP BY city"
        ).fetchall()
    return {city: max_ts for city, max_ts in rows if max_ts is not None}


def save_records_to_db(df: pd.DataFrame, db_path: Path = DB_PATH) -> dict[str, int]:
    """
    Insert air quality records into SQLite while preventing duplicate (city, timestamp) rows.

    Returns a dictionary with counts of attempted rows, newly inserted/updated rows, and total rows.
    """
    initialize_database(db_path)
    if df.empty:
        total_rows = get_record_count(db_path)
        return {"attempted": 0, "inserted": 0, "total_in_db": total_rows}

    required_columns = [
        "timestamp",
        "city",
        "latitude",
        "longitude",
        "pm2_5",
        "pm10",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "us_aqi",
        "data_source",
        "retrieved_at",
    ]
    working_df = df.copy()
    for col in required_columns:
        if col not in working_df.columns:
            working_df[col] = None

    working_df["timestamp"] = working_df["timestamp"].astype(str)
    working_df = working_df.drop_duplicates(subset=["city", "timestamp"], keep="last")

    records = [
        tuple(None if pd.isna(val) else val for val in row)
        for row in working_df[required_columns].itertuples(index=False, name=None)
    ]

    insert_sql = """
    INSERT OR IGNORE INTO air_quality (
        timestamp, city, latitude, longitude,
        pm2_5, pm10, carbon_monoxide, nitrogen_dioxide,
        sulphur_dioxide, ozone, us_aqi, data_source, retrieved_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """

    with get_connection(db_path) as conn:
        before_count = conn.execute("SELECT COUNT(*) FROM air_quality").fetchone()[0]
        conn.executemany(insert_sql, records)
        conn.commit()
        after_count = conn.execute("SELECT COUNT(*) FROM air_quality").fetchone()[0]

    inserted_count = after_count - before_count
    logger.info(
        "SQLite save complete: attempted=%d, inserted=%d, total=%d",
        len(records),
        inserted_count,
        after_count,
    )
    return {
        "attempted": len(records),
        "inserted": inserted_count,
        "total_in_db": after_count,
    }


def load_records_from_db(
    db_path: Path = DB_PATH, city: Optional[str] = None
) -> pd.DataFrame:
    """Load air quality records from SQLite ordered by city and timestamp."""
    if not db_path.exists():
        return pd.DataFrame()
    initialize_database(db_path)
    query = """
    SELECT
        timestamp, city, latitude, longitude,
        pm2_5, pm10, carbon_monoxide, nitrogen_dioxide,
        sulphur_dioxide, ozone, us_aqi, data_source, retrieved_at
    FROM air_quality
    """
    params: tuple = ()
    if city:
        query += " WHERE city = ?"
        params = (city,)
    query += " ORDER BY city ASC, timestamp ASC"

    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_record_count(db_path: Path = DB_PATH) -> int:
    """Return total number of stored rows in the air_quality table."""
    if not db_path.exists():
        return 0
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM air_quality").fetchone()[0])
