"""
Exploratory Data Analysis Module (Module 3 - Aniqa Sayeed).

Generates all 14 required air quality analyses and saves high-resolution PNG
visualisations into the visualisations/ folder, plus a structured JSON summary
of actual observed metrics (no hardcoded or fabricated findings).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    AQI_CATEGORY_COLORS,
    AQI_CATEGORY_ORDER,
    CLEANED_CSV_PATH,
    POLLUTANT_COLUMNS,
    POLLUTANT_DISPLAY_NAMES,
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
    VISUALISATIONS_DIR,
    ensure_directories,
    setup_logging,
)

logger = logging.getLogger("air_quality_project.analysis")

EDA_SUMMARY_PATH: Path = PROCESSED_DATA_DIR / "eda_summary.json"


def _configure_plot_style() -> None:
    """Apply consistent, clean environmental-analytics styling across all charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 15,
            "figure.titleweight": "bold",
        }
    )


def _save_figure(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    """Save figure tightly at 300 DPI and close to free memory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Saved chart: %s", path)
    return path


def _plot_average_aqi_by_city(df: pd.DataFrame, output_dir: Path) -> Path:
    city_avg = df.groupby("city")[TARGET_COLUMN].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(city_avg.index, city_avg.values, color="#006D77", edgecolor="#003B46", width=0.6)
    ax.axhline(50, color="#2E8B57", linestyle="--", linewidth=1, label="Good Threshold (50)")
    ax.axhline(100, color="#E6B800", linestyle="--", linewidth=1, label="Moderate Threshold (100)")
    ax.axhline(150, color="#FF7E00", linestyle="--", linewidth=1, label="USG Threshold (150)")

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1.5,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("1. Average US AQI by City (Open-Meteo Modelled Data)")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean US AQI")
    ax.legend(loc="upper right")
    plt.xticks(rotation=20)
    return _save_figure(fig, output_dir, "01_average_aqi_by_city.png")


def _plot_daily_aqi_trends(df: pd.DataFrame, output_dir: Path) -> Path:
    daily = df.groupby(["date_dt", "city"])[TARGET_COLUMN].mean().reset_index()
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.lineplot(data=daily, x="date_dt", y=TARGET_COLUMN, hue="city", linewidth=1.6, ax=ax)
    ax.set_title("2. Daily Mean US AQI Trends Across Indian Cities")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Mean US AQI")
    ax.legend(title="City", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.autofmt_xdate()
    return _save_figure(fig, output_dir, "02_daily_aqi_trends.png")


def _plot_monthly_aqi_trends(df: pd.DataFrame, output_dir: Path) -> Path:
    df_m = df.copy()
    df_m["year_month"] = df_m["timestamp_dt"].dt.to_period("M").astype(str)
    monthly = df_m.groupby(["year_month", "city"])[TARGET_COLUMN].mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.lineplot(
        data=monthly,
        x="year_month",
        y=TARGET_COLUMN,
        hue="city",
        marker="o",
        linewidth=2,
        ax=ax,
    )
    ax.set_title("3. Monthly Mean US AQI Trends by City")
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Monthly Mean US AQI")
    ax.legend(title="City", bbox_to_anchor=(1.02, 1), loc="upper left")
    return _save_figure(fig, output_dir, "03_monthly_aqi_trends.png")


def _plot_hourly_pollution_patterns(
    df: pd.DataFrame,
    output_dir: Path,
    valid_aqi_df: pd.DataFrame,
) -> Path:
    hourly_aqi = valid_aqi_df.groupby(["hour", "city"])[TARGET_COLUMN].mean().reset_index()
    hourly_pm25 = df.groupby("hour")["pm2_5"].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.lineplot(data=hourly_aqi, x="hour", y=TARGET_COLUMN, hue="city", linewidth=1.6, ax=axes[0])
    axes[0].set_title("4a. Diurnal US AQI Pattern by City (IST)")
    axes[0].set_xlabel("Hour of Day (0–23 IST)")
    axes[0].set_ylabel("Mean US AQI")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(title="City", fontsize=8)

    sns.lineplot(
        data=hourly_pm25,
        x="hour",
        y="pm2_5",
        marker="o",
        color="#E76F51",
        linewidth=2.2,
        ax=axes[1],
    )
    axes[1].set_title("4b. Overall Hourly Mean PM2.5 Concentration")
    axes[1].set_xlabel("Hour of Day (0–23 IST)")
    axes[1].set_ylabel("Mean PM2.5 (µg/m³)")
    axes[1].set_xticks(range(0, 24, 2))

    fig.suptitle("4. Hourly Pollution Patterns (Asia/Kolkata)", y=1.02)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "04_hourly_pollution_patterns.png")


def _plot_pm25_trends(df: pd.DataFrame, output_dir: Path) -> Path:
    daily_pm25 = df.groupby(["date_dt", "city"])["pm2_5"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.lineplot(data=daily_pm25, x="date_dt", y="pm2_5", hue="city", linewidth=1.6, ax=ax)
    ax.set_title("5. Daily Mean PM2.5 Concentration Trends by City")
    ax.set_xlabel("Date")
    ax.set_ylabel("PM2.5 Concentration (µg/m³)")
    ax.legend(title="City", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.autofmt_xdate()
    return _save_figure(fig, output_dir, "05_pm25_concentration_trends.png")


def _plot_pm10_trends(df: pd.DataFrame, output_dir: Path) -> Path:
    daily_pm10 = df.groupby(["date_dt", "city"])["pm10"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.lineplot(data=daily_pm10, x="date_dt", y="pm10", hue="city", linewidth=1.6, ax=ax)
    ax.set_title("6. Daily Mean PM10 Concentration Trends by City")
    ax.set_xlabel("Date")
    ax.set_ylabel("PM10 Concentration (µg/m³)")
    ax.legend(title="City", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.autofmt_xdate()
    return _save_figure(fig, output_dir, "06_pm10_concentration_trends.png")


def _plot_city_wise_pollutant_comparison(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot each pollutant on its own scale to avoid misleading multi-scale comparisons."""
    city_means = df.groupby("city")[POLLUTANT_COLUMNS].mean()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()
    palette = ["#006D77", "#1D3557", "#E76F51", "#2A9D8F", "#F4A261", "#457B9D"]

    for idx, col in enumerate(POLLUTANT_COLUMNS):
        ax = axes_flat[idx]
        ordered = city_means[col].sort_values(ascending=False)
        ax.bar(ordered.index, ordered.values, color=palette[idx], edgecolor="#222222", alpha=0.9)
        ax.set_title(POLLUTANT_DISPLAY_NAMES[col])
        ax.set_ylabel("Mean (µg/m³)")
        ax.tick_params(axis="x", rotation=35)

    fig.suptitle(
        "7. City-Wise Mean Pollutant Comparison (Independent Scales in µg/m³)",
        y=1.01,
    )
    fig.tight_layout()
    return _save_figure(fig, output_dir, "07_city_wise_pollutant_comparison.png")


def _plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    cols = POLLUTANT_COLUMNS + [TARGET_COLUMN]
    corr = df[cols].corr()
    labels = [POLLUTANT_DISPLAY_NAMES[c].replace(" (µg/m³)", "") for c in cols]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        vmin=-1,
        vmax=1,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("8. Correlation Heatmap: Pollutants vs US AQI")
    fig.tight_layout()
    return _save_figure(fig, output_dir, "08_pollutant_correlation_heatmap.png")


def _plot_aqi_category_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    present_categories = [cat for cat in AQI_CATEGORY_ORDER if cat in df["aqi_category"].unique()]
    counts = df["aqi_category"].value_counts().reindex(present_categories, fill_value=0)
    colors = [AQI_CATEGORY_COLORS[cat] for cat in present_categories]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    bars = axes[0].bar(present_categories, counts.values, color=colors, edgecolor="#222222")
    for bar in bars:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + max(counts.values) * 0.015,
            f"{int(h):,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_title("9a. Overall US AQI Category Counts")
    axes[0].set_ylabel("Hourly Records")
    axes[0].tick_params(axis="x", rotation=25)

    city_cat = (
        pd.crosstab(df["city"], df["aqi_category"], normalize="index")
        .reindex(columns=present_categories, fill_value=0)
        * 100
    )
    city_cat.plot(
        kind="bar",
        stacked=True,
        color=colors,
        edgecolor="white",
        linewidth=0.4,
        ax=axes[1],
    )
    axes[1].set_title("9b. City-Wise US AQI Category Share (%)")
    axes[1].set_ylabel("Percentage of Hours (%)")
    axes[1].set_xlabel("City")
    axes[1].legend(title="US AQI Category", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    axes[1].tick_params(axis="x", rotation=25)

    fig.suptitle("9. US AQI Category Distribution", y=1.02)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "09_aqi_category_distribution.png")


def _plot_pollutant_distributions(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()
    for idx, col in enumerate(POLLUTANT_COLUMNS):
        ax = axes_flat[idx]
        sns.histplot(df[col], bins=40, kde=True, color="#006D77", ax=ax)
        ax.axvline(df[col].mean(), color="#D9381E", linestyle="--", linewidth=1.4, label=f"Mean: {df[col].mean():.1f}")
        ax.axvline(df[col].median(), color="#E6B800", linestyle="-.", linewidth=1.4, label=f"Median: {df[col].median():.1f}")
        ax.set_title(POLLUTANT_DISPLAY_NAMES[col])
        ax.set_xlabel("Concentration (µg/m³)")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)

    fig.suptitle("10. Pollutant Concentration Distributions (Independent Scales)", y=1.01)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "10_pollutant_concentration_distribution.png")


def _plot_most_and_least_polluted_cities(df: pd.DataFrame, output_dir: Path) -> Path:
    city_stats = (
        df.groupby("city")[TARGET_COLUMN]
        .agg(["mean", "median", "max", "std"])
        .sort_values("mean", ascending=True)
    )
    colors = [
        "#2E8B57" if i == 0 else ("#D9381E" if i == len(city_stats) - 1 else "#457B9D")
        for i in range(len(city_stats))
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bars = ax.barh(city_stats.index, city_stats["mean"], color=colors, edgecolor="#222222")
    for bar, (_, row) in zip(bars, city_stats.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"Mean: {row['mean']:.1f} | Max: {row['max']:.0f}",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, city_stats["mean"].max() * 1.32)
    ax.set_title("11. Most and Least Polluted Cities (Ranked by Mean US AQI)")
    ax.set_xlabel("Mean US AQI (Green = Least Polluted, Red = Most Polluted)")
    ax.set_ylabel("City")
    return _save_figure(fig, output_dir, "11_most_and_least_polluted_cities.png")


def _plot_pollutants_vs_aqi(df: pd.DataFrame, output_dir: Path) -> Path:
    # Sample up to 3,000 points for crisp, readable scatter plots
    sample_df = df.sample(n=min(3000, len(df)), random_state=42)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()

    for idx, col in enumerate(POLLUTANT_COLUMNS):
        ax = axes_flat[idx]
        sns.regplot(
            data=sample_df,
            x=col,
            y=TARGET_COLUMN,
            scatter_kws={"alpha": 0.25, "s": 12, "color": "#006D77"},
            line_kws={"color": "#D9381E", "linewidth": 2},
            ax=ax,
        )
        r_val = df[col].corr(df[TARGET_COLUMN])
        ax.set_title(f"{POLLUTANT_DISPLAY_NAMES[col]} vs US AQI (r = {r_val:.2f})")
        ax.set_xlabel(POLLUTANT_DISPLAY_NAMES[col])
        ax.set_ylabel("US AQI")

    fig.suptitle("12. Relationship Between Pollutant Concentrations and US AQI", y=1.01)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "12_pollutants_vs_aqi_relationship.png")


def _plot_seasonal_patterns(df: pd.DataFrame, output_dir: Path) -> Path:
    season_order = [s for s in ["Monsoon", "Post-Monsoon", "Winter", "Summer"] if s in df["season"].unique()]
    seasonal = df.groupby(["season", "city"])[TARGET_COLUMN].mean().reset_index()

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    sns.barplot(
        data=seasonal,
        x="city",
        y=TARGET_COLUMN,
        hue="season",
        hue_order=season_order,
        palette="viridis",
        ax=ax,
    )
    ax.set_title("13. Seasonal Mean US AQI Patterns by City (Observed Period)")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean US AQI")
    ax.legend(title="Season")
    plt.xticks(rotation=20)
    return _save_figure(fig, output_dir, "13_seasonal_pollution_patterns.png")


def _plot_boxplots_outliers(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes_flat = axes.flatten()

    for idx, col in enumerate(POLLUTANT_COLUMNS):
        ax = axes_flat[idx]
        sns.boxplot(data=df, x="city", y=col, color="#83C5BE", fliersize=2, ax=ax)
        ax.set_title(POLLUTANT_DISPLAY_NAMES[col])
        ax.set_xlabel("")
        ax.set_ylabel("Concentration (µg/m³)")
        ax.tick_params(axis="x", rotation=35)

    fig.suptitle("14. City-Wise Pollutant Box Plots and Outlier Analysis", y=1.01)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "14_pollutant_boxplots_outliers.png")


def run_exploratory_analysis(
    cleaned_csv_path: Path = CLEANED_CSV_PATH,
    output_dir: Path = VISUALISATIONS_DIR,
    summary_path: Path = EDA_SUMMARY_PATH,
) -> Dict[str, Any]:
    """Execute all 14 EDA analyses, save PNG charts, and persist observed EDA statistics."""
    ensure_directories()
    if not cleaned_csv_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {cleaned_csv_path}. Run preprocessing first."
        )

    df = pd.read_csv(cleaned_csv_path)
    if "aqi_out_of_documented_range" in df.columns:
        out_of_range = df["aqi_out_of_documented_range"].fillna(False).astype(bool)
    else:
        out_of_range = ~df[TARGET_COLUMN].between(0, 500)
    valid_aqi_df = df.loc[~out_of_range].copy()
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    df["date_dt"] = pd.to_datetime(df["date"])
    valid_aqi_df["timestamp_dt"] = pd.to_datetime(valid_aqi_df["timestamp"])
    valid_aqi_df["date_dt"] = pd.to_datetime(valid_aqi_df["date"])

    _configure_plot_style()

    generated_charts: List[str] = [
        str(_plot_average_aqi_by_city(valid_aqi_df, output_dir)),
        str(_plot_daily_aqi_trends(valid_aqi_df, output_dir)),
        str(_plot_monthly_aqi_trends(valid_aqi_df, output_dir)),
        str(_plot_hourly_pollution_patterns(df, output_dir, valid_aqi_df)),
        str(_plot_pm25_trends(df, output_dir)),
        str(_plot_pm10_trends(df, output_dir)),
        str(_plot_city_wise_pollutant_comparison(df, output_dir)),
        str(_plot_correlation_heatmap(valid_aqi_df, output_dir)),
        str(_plot_aqi_category_distribution(valid_aqi_df, output_dir)),
        str(_plot_pollutant_distributions(df, output_dir)),
        str(_plot_most_and_least_polluted_cities(valid_aqi_df, output_dir)),
        str(_plot_pollutants_vs_aqi(valid_aqi_df, output_dir)),
        str(_plot_seasonal_patterns(valid_aqi_df, output_dir)),
        str(_plot_boxplots_outliers(df, output_dir)),
    ]

    city_aqi = valid_aqi_df.groupby("city")[TARGET_COLUMN].agg(["mean", "median", "min", "max"]).round(2)
    city_aqi_sorted = city_aqi.sort_values("mean", ascending=False)
    most_polluted_city = str(city_aqi_sorted.index[0])
    least_polluted_city = str(city_aqi_sorted.index[-1])

    correlations = (
        valid_aqi_df[POLLUTANT_COLUMNS + [TARGET_COLUMN]]
        .corr()[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .round(4)
        .to_dict()
    )
    hourly_mean = valid_aqi_df.groupby("hour")[TARGET_COLUMN].mean()
    peak_hour = int(hourly_mean.idxmax())
    lowest_hour = int(hourly_mean.idxmin())

    seasonal_means = valid_aqi_df.groupby("season")[TARGET_COLUMN].mean().round(2).to_dict()
    category_counts = valid_aqi_df["aqi_category"].value_counts().to_dict()

    eda_summary: Dict[str, Any] = {
        "total_records": int(len(df)),
        "valid_aqi_records": int(len(valid_aqi_df)),
        "out_of_documented_range_aqi_records": int(out_of_range.sum()),
        "date_range": {
            "start": str(df["timestamp_dt"].min()),
            "end": str(df["timestamp_dt"].max()),
        },
        "overall_us_aqi": {
            "mean": round(float(valid_aqi_df[TARGET_COLUMN].mean()), 2),
            "median": round(float(valid_aqi_df[TARGET_COLUMN].median()), 2),
            "min": round(float(valid_aqi_df[TARGET_COLUMN].min()), 2),
            "max": round(float(valid_aqi_df[TARGET_COLUMN].max()), 2),
        },
        "most_polluted_city": {
            "city": most_polluted_city,
            "mean_us_aqi": float(city_aqi_sorted.loc[most_polluted_city, "mean"]),
            "max_us_aqi": float(city_aqi_sorted.loc[most_polluted_city, "max"]),
        },
        "least_polluted_city": {
            "city": least_polluted_city,
            "mean_us_aqi": float(city_aqi_sorted.loc[least_polluted_city, "mean"]),
            "max_us_aqi": float(city_aqi_sorted.loc[least_polluted_city, "max"]),
        },
        "city_aqi_summary": city_aqi_sorted.to_dict(orient="index"),
        "correlations_with_us_aqi": correlations,
        "peak_pollution_hour_ist": peak_hour,
        "lowest_pollution_hour_ist": lowest_hour,
        "seasonal_mean_us_aqi": seasonal_means,
        "aqi_category_counts": category_counts,
        "charts_generated_count": len(generated_charts),
        "charts_generated": generated_charts,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    logger.info("Completed EDA: generated %d visualisations in %s", len(generated_charts), output_dir)
    return eda_summary


def main() -> None:
    """CLI entrypoint for standalone exploratory data analysis."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Run EDA and generate air quality visualisations.")
    parser.add_argument("--input", type=Path, default=CLEANED_CSV_PATH, help="Path to cleaned CSV.")
    parser.add_argument("--output-dir", type=Path, default=VISUALISATIONS_DIR, help="Output directory for PNG charts.")
    args = parser.parse_args()

    summary = run_exploratory_analysis(cleaned_csv_path=args.input, output_dir=args.output_dir)
    print(f"Generated {summary['charts_generated_count']} EDA charts.")
    print(f"Most polluted city: {summary['most_polluted_city']}")
    print(f"Least polluted city: {summary['least_polluted_city']}")


if __name__ == "__main__":
    main()
