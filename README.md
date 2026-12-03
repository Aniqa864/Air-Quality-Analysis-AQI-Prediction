# Air Quality Analysis and AQI Prediction

An end-to-end academic mini project exploring air pollution across eight Indian cities using Python, Random Forest, SQLite and Power BI. The project combines hourly air-quality data collection, preprocessing, exploratory analysis, machine learning and interactive reporting.

## Project overview

- Collect hourly air-quality data through the Open-Meteo Air Quality API.
- Clean and validate pollutant concentrations and US AQI records.
- Compare pollution patterns across cities, dates and hours.
- Estimate same-timestamp US AQI using a Random Forest regression model.
- Communicate findings through a three-page interactive Power BI dashboard.

## Dataset

| Attribute | Details |
|---|---|
| Source | Open-Meteo Air Quality API (CAMS model-based data) |
| Period | August–December 2026 |
| Frequency | Hourly |
| Cities | Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Mumbai, Noida, Pune |
| Records | 23,168 |
| Flagged AQI records | 89 |
| Valid AQI records | 23,079 |
| Pollutants | PM2.5, PM10, CO, NO2, SO2, O3 |
| Target | US AQI |

Source: [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api).

**Data limitations:** CAMS data are model-based estimates, not direct CPCB monitoring-station measurements. US AQI is not India's CPCB AQI. Records outside the documented 0–500 range are flagged, and original API values are preserved. The model estimates AQI from pollutant concentrations at the same timestamp; it is not a future forecast.

## Workflow

```text
Open-Meteo API
    -> Raw data and SQLite storage
    -> Preprocessing and validation
    -> Exploratory data analysis
    -> Random Forest training and evaluation
    -> Power BI dataset exports
    -> Interactive dashboard
```

## Model performance

The final recorded Random Forest evaluation used 18,439 valid training records and 4,640 test records.

| Metric | Result |
|---|---:|
| R² | 0.7179 |
| RMSE | 30.2469 |
| MAE | 22.8182 |

RMSE and MAE are expressed in AQI points. These results describe the recorded evaluation snapshot and may change when the pipeline is rerun. Since pollutant concentrations are inputs to AQI itself, the results should not be interpreted as evidence of future forecasting accuracy.

## Power BI dashboard
The dashboard contains three interactive report pages with city and date filters.
### Air Quality Overview
![Air Quality Overview](screenshots/air_quality_overview.png)
### Pollutant Trends and Analysis
![Pollutant Analysis](screenshots/pollutant_analysis.png)
### AQI Estimation and Model Performance
![AQI Prediction](screenshots/aqi_prediction.png)
The original Power BI report is retained locally. This repository includes dashboard previews, source CSV files, DAX measures and supporting documentation.
Air quality data: [Open-Meteo](https://open-meteo.com/en/docs/air-quality-api) and [CAMS](https://atmosphere.copernicus.eu/).

## Technology stack

Python, Requests, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, SQLite, Jupyter, Pytest and Microsoft Power BI.

## Project structure

```text
Air-Quality-Analysis-AQI-Prediction/
├── data/                 # Raw, processed and prediction datasets
├── database/             # SQLite database
├── dashboard/            # Power BI source CSVs and supporting files
├── notebooks/            # Preprocessing, EDA and evaluation notebooks
├── screenshots/          # Power BI dashboard previews
├── src/                  # Python modules
├── tests/                # Automated tests
├── visualisations/       # Generated analysis charts
├── .gitignore            # Git exclusion rules
├── main.py               # Pipeline entry point
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

## Getting started

Open a PowerShell terminal in the project directory. For a fresh checkout, create a virtual environment; if one already exists, skip the first command.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the complete pipeline:

```powershell
.\.venv\Scripts\python.exe main.py
```

Use existing raw data without requesting new API data:

```powershell
.\.venv\Scripts\python.exe main.py --skip-fetch
```

This regenerates analysis outputs and retrains the model. To preserve the submitted snapshot, view the included dashboard screenshots without rerunning the pipeline.

Run individual stages:

```powershell
.\.venv\Scripts\python.exe main.py --preprocess-only
.\.venv\Scripts\python.exe main.py --analyze-only
.\.venv\Scripts\python.exe main.py --train-only
```

Use `--full-refresh --history-days 120` only when intentionally fetching the full history window again.

Run automated tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Team contributions

| Team member | Responsibility |
|---|---|
| Ruchi Patel | API integration and data collection |
| Aniqa Sayeed | Data preprocessing and exploratory analysis |
| Priya Pandey | AQI estimation and Power BI dashboard |

## Future improvements

- Compare results with independent monitoring-station observations.
- Evaluate generalisation across unseen cities and time periods.
- Develop a separate forecasting model using lagged inputs and future-oriented validation.
- Parameterise Power BI source paths for easier sharing.

Developed as an academic mini project.
## Data attribution and licence
Air quality data is provided by the Copernicus Atmosphere Monitoring Service (CAMS) through the Open-Meteo Air Quality API.
API data licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The data has been cleaned, validated, transformed and used for exploratory analysis, machine learning and dashboard visualisation.
- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [Open-Meteo Data Licence](https://open-meteo.com/en/license)
- [Copernicus Atmosphere Monitoring Service](https://atmosphere.copernicus.eu/)
The trained model and original Power BI report are not distributed in this repository.