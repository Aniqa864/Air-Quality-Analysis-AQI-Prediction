"""
API Integration and Data Collection Module (Module 1 - Ruchi Patel).

Collects hourly air quality and pollutant data from the Open-Meteo Air Quality API
for configured Indian cities in the Asia/Kolkata timezone, enforces historical-only
filtering (no future forecast rows), prevents duplicates in CSV and SQLite, and
supports incremental updates.

Note: Open-Meteo provides model-based atmospheric composition data (CAMS), which is
distinct from direct CPCB ground monitoring station measurements.
"""

from __future__ import annotations

import argparse
import logging
import ssl
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.poolmanager import PoolManager

from src.config import (
    API_URL,
    CITIES,
    CITY_REQUEST_DELAY_SECONDS,
    DATA_SOURCE_NAME,
    DB_PATH,
    DEFAULT_HISTORY_DAYS,
    HOURLY_API_PARAMETERS,
    MAX_RETRIES,
    RAW_CSV_PATH,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_SECONDS,
    TIMEZONE,
    ensure_directories,
    setup_logging,
)
from src.database import (
    get_latest_timestamps_by_city,
    load_records_from_db,
    save_records_to_db,
)

logger = logging.getLogger("air_quality_project.api")


class _SystemSSLAdapter(HTTPAdapter):
    """HTTPAdapter using the OS trust store (ssl.create_default_context) for TLS verification."""

    def init_poolmanager(self, connections: int, maxsize: int, block: bool = False, **pool_kwargs: Any) -> None:
        pool_kwargs["ssl_context"] = ssl.create_default_context()
        self.poolmanager = PoolManager(num_pools=connections, maxsize=maxsize, block=block, **pool_kwargs)


def create_http_session() -> requests.Session:
    """Create a requests.Session configured with OS-trusted SSL verification."""
    session = requests.Session()
    session.mount("https://", _SystemSSLAdapter())
    return session


def get_current_ist_hour() -> datetime:
    """Return the current wall-clock hour in Asia/Kolkata as a naive datetime."""
    now_ist = datetime.now(ZoneInfo(TIMEZONE))
    return now_ist.replace(minute=0, second=0, microsecond=0, tzinfo=None)


def parse_open_meteo_response(
    payload: Dict[str, Any],
    city: str,
    latitude: float,
    longitude: float,
    retrieved_at: Optional[str] = None,
    cutoff_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Convert an Open-Meteo Air Quality JSON response into a standardized DataFrame.

    - Gracefully handles missing or unavailable pollutant parameters.
    - Excludes any future forecast records beyond `cutoff_time` (defaults to current IST hour).
    """
    if not isinstance(payload, dict) or "hourly" not in payload:
        raise ValueError(f"Malformed API response for {city}: missing 'hourly' section.")

    hourly = payload["hourly"]
    times = hourly.get("time")
    if not times:
        logger.warning("No hourly timestamps returned for city=%s", city)
        return pd.DataFrame()

    n_rows = len(times)
    retrieved_ts = retrieved_at or datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d %H:%M:%S %Z")
    cutoff = cutoff_time or get_current_ist_hour()

    data: Dict[str, Any] = {
        "timestamp": times,
        "city": [city] * n_rows,
        "latitude": [float(payload.get("latitude", latitude))] * n_rows,
        "longitude": [float(payload.get("longitude", longitude))] * n_rows,
    }

    for param in HOURLY_API_PARAMETERS:
        values = hourly.get(param)
        if values is None:
            logger.warning("Parameter '%s' unavailable in API response for %s; filling with NA.", param, city)
            data[param] = [pd.NA] * n_rows
        elif len(values) != n_rows:
            logger.warning(
                "Length mismatch for '%s' in %s (%d vs %d); padding/truncating.",
                param,
                city,
                len(values),
                n_rows,
            )
            padded = list(values[:n_rows]) + [pd.NA] * max(0, n_rows - len(values))
            data[param] = padded
        else:
            data[param] = values

    data["data_source"] = [DATA_SOURCE_NAME] * n_rows
    data["retrieved_at"] = [retrieved_ts] * n_rows

    df = pd.DataFrame(data)
    df["_parsed_ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["_parsed_ts"]).copy()

    # Keep only historical/observed hours up to the current IST hour (exclude future forecasts)
    before_filter = len(df)
    df = df[df["_parsed_ts"] <= cutoff].copy()
    excluded_future = before_filter - len(df)
    if excluded_future > 0:
        logger.info("Excluded %d future forecast rows for %s (cutoff=%s).", excluded_future, city, cutoff)

    df["timestamp"] = df["_parsed_ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df.drop(columns=["_parsed_ts"]).reset_index(drop=True)
    return df


def _request_with_retries(
    session: requests.Session,
    params: Dict[str, Any],
    city: str,
) -> Dict[str, Any]:
    """Execute a GET request to Open-Meteo with timeout, retries, and 429 rate-limit handling."""
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait_seconds = float(retry_after) if retry_after else RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "Rate-limited (HTTP 429) for %s on attempt %d/%d. Waiting %.1fs.",
                    city,
                    attempt,
                    MAX_RETRIES,
                    wait_seconds,
                )
                time.sleep(wait_seconds)
                continue

            if response.status_code >= 500:
                wait_seconds = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "Server error HTTP %d for %s on attempt %d/%d. Retrying in %.1fs.",
                    response.status_code,
                    city,
                    attempt,
                    MAX_RETRIES,
                    wait_seconds,
                )
                time.sleep(wait_seconds)
                continue

            response.raise_for_status()
            return response.json()

        except requests.Timeout as exc:
            last_error = exc
            logger.warning("Request timed out for %s (attempt %d/%d): %s", city, attempt, MAX_RETRIES, exc)
        except requests.RequestException as exc:
            last_error = exc
            # Do not retry 4xx client errors other than 429
            if getattr(exc, "response", None) is not None and 400 <= exc.response.status_code < 500:
                raise RuntimeError(
                    f"API client error for {city} (HTTP {exc.response.status_code}): {exc.response.text}"
                ) from exc
            logger.warning("Network error for %s (attempt %d/%d): %s", city, attempt, MAX_RETRIES, exc)

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1)))

    raise RuntimeError(f"Failed to fetch data for {city} after {MAX_RETRIES} attempts: {last_error}")


def fetch_city_air_quality(
    city: str,
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """
    Fetch historical hourly air quality data for a single city between start_date and end_date.

    Falls back to `past_days=92, forecast_days=0` if the API rejects the requested date range.
    """
    own_session = session is None
    active_session = session or create_http_session()
    retrieved_at = datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d %H:%M:%S %Z")

    params: Dict[str, Any] = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_API_PARAMETERS),
        "timezone": TIMEZONE,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
    }

    try:
        try:
            payload = _request_with_retries(active_session, params, city)
        except RuntimeError as exc:
            if "400" in str(exc):
                logger.warning(
                    "Date range %s..%s rejected by API for %s (%s). Falling back to past_days=92.",
                    start_date,
                    end_date,
                    city,
                    exc,
                )
                fallback_params = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "hourly": ",".join(HOURLY_API_PARAMETERS),
                    "timezone": TIMEZONE,
                    "past_days": 92,
                    "forecast_days": 0,
                }
                payload = _request_with_retries(active_session, fallback_params, city)
            else:
                raise

        return parse_open_meteo_response(
            payload=payload,
            city=city,
            latitude=latitude,
            longitude=longitude,
            retrieved_at=retrieved_at,
        )
    finally:
        if own_session:
            active_session.close()


def collect_air_quality_data(
    cities: Optional[Dict[str, Dict[str, float]]] = None,
    history_days: int = DEFAULT_HISTORY_DAYS,
    full_refresh: bool = False,
    raw_csv_path: Path = RAW_CSV_PATH,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """
    Collect air quality data for all configured cities, persist into SQLite and CSV,
    and return the complete deduplicated raw dataset.
    """
    ensure_directories()
    target_cities = cities or CITIES
    today_ist = datetime.now(ZoneInfo(TIMEZONE)).date()
    default_start = today_ist - timedelta(days=history_days)

    latest_by_city = {} if full_refresh else get_latest_timestamps_by_city(db_path)

    collected_frames = []
    failed_cities = []

    with create_http_session() as session:
        for idx, (city, coords) in enumerate(target_cities.items()):
            lat = coords["latitude"]
            lon = coords["longitude"]

            if city in latest_by_city:
                last_dt = pd.to_datetime(latest_by_city[city]).date()
                # Re-fetch 1 overlap day to catch any revised recent hours; duplicates are ignored by DB
                start_date = max(default_start, last_dt - timedelta(days=1))
                mode = "incremental"
            else:
                start_date = default_start
                mode = "initial"

            logger.info(
                "Fetching %s data for %s (lat=%.4f, lon=%.4f, %s to %s)...",
                mode,
                city,
                lat,
                lon,
                start_date,
                today_ist,
            )

            try:
                city_df = fetch_city_air_quality(
                    city=city,
                    latitude=lat,
                    longitude=lon,
                    start_date=start_date,
                    end_date=today_ist,
                    session=session,
                )
                logger.info("Retrieved %d historical hourly rows for %s.", len(city_df), city)
                collected_frames.append(city_df)
            except Exception as exc:
                logger.error("Failed collecting data for %s: %s", city, exc)
                failed_cities.append((city, str(exc)))

            if idx < len(target_cities) - 1:
                time.sleep(CITY_REQUEST_DELAY_SECONDS)

    if not collected_frames and failed_cities:
        raise RuntimeError(f"All city API requests failed: {failed_cities}")

    if collected_frames:
        batch_df = pd.concat(collected_frames, ignore_index=True)
        save_stats = save_records_to_db(batch_df, db_path=db_path)
        logger.info("Database sync summary: %s", save_stats)

    combined_df = load_records_from_db(db_path=db_path)
    if combined_df.empty and collected_frames:
        combined_df = pd.concat(collected_frames, ignore_index=True).drop_duplicates(
            subset=["city", "timestamp"], keep="last"
        )

    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(raw_csv_path, index=False, encoding="utf-8")
    logger.info("Saved raw dataset (%d rows) to %s", len(combined_df), raw_csv_path)

    if failed_cities:
        logger.warning("Completed with partial city failures: %s", failed_cities)

    return combined_df


def main() -> None:
    """CLI entrypoint for standalone API data collection."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Collect Indian city air quality data from Open-Meteo.")
    parser.add_argument(
        "--history-days",
        type=int,
        default=DEFAULT_HISTORY_DAYS,
        help=f"Number of past days to retrieve on initial run (default: {DEFAULT_HISTORY_DAYS}).",
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Re-fetch the full historical window instead of incremental updates.",
    )
    args = parser.parse_args()

    df = collect_air_quality_data(
        history_days=args.history_days,
        full_refresh=args.full_refresh,
    )
    print(f"Raw dataset ready: {len(df)} records across {df['city'].nunique() if not df.empty else 0} cities.")


if __name__ == "__main__":
    main()
