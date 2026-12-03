# Power BI Dashboard Construction & Integration Guide

**Module 5 — Assigned Team Member:** Priya Pandey  
**Project:** Air Quality Analysis and AQI Prediction Using Python and Power BI  

> **Important Note on `.pbix` Files:**  
> Microsoft Power BI `.pbix` files contain a proprietary compressed Analysis Services (`DataModel`) binary format that cannot be safely generated programmatically from Python without risking file corruption. Therefore, this repository provides all **Power BI-ready CSV datasets**, **DAX measures** (`dax_measures.txt`), **table relationships**, **Power Query steps**, and **step-by-step build instructions** to construct the 3-page dashboard cleanly in **Microsoft Power BI Desktop**.

---

## 1. Datasets Generated for Power BI

Run the Python pipeline (`python main.py`) before opening Power BI Desktop. It generates three clean CSV tables inside `dashboard/`:

| File | Purpose | Key Columns |
| --- | --- | --- |
| `dashboard/power_bi_dataset.csv` | Main historical + test-prediction fact table | `timestamp`, `city`, `latitude`, `longitude`, six pollutant fields, `us_aqi`, `aqi_out_of_documented_range`, date features, `aqi_category`, `is_test_set`, actual/predicted AQI, and error fields |
| `dashboard/model_metrics.csv` | Model comparison metrics table | `model_name`, `r2_score`, `rmse`, `mae`, `is_primary` |
| `dashboard/feature_importance.csv` | Random Forest pollutant importance ranking | `feature`, `display_name`, `importance`, `importance_pct` |

---

## 2. Environmental Analytics Color Theme

Apply a clean environmental analytics palette across all three pages:

- **Primary Dark Teal:** `#006D77` (headers, primary bars, main KPI accents)
- **Deep Navy Blue:** `#1D3557` (actual AQI lines, secondary charts)
- **Accent Orange / Coral:** `#E76F51` (predicted AQI lines, alert highlights)
- **Canvas Background:** `#F8F9FA` (light grey)
- **Card / Visual Background:** `#FFFFFF` (white with subtle 1px `#E0E4E8` border)

### Standard US AQI Category Colors
Use these exact hex codes for the `aqi_category` legend and conditional formatting:
- **Good (0–50):** `#2E8B57`
- **Moderate (51–100):** `#E6B800`
- **Unhealthy for Sensitive Groups (101–150):** `#FF7E00`
- **Unhealthy (151–200):** `#D9381E`
- **Very Unhealthy (201–300):** `#8F3F97`
- **Hazardous (301+):** `#7E0023`

---

## 3. Importing Data & Power Query Transformations

1. Open **Microsoft Power BI Desktop** → **Get Data** → **Text/CSV**.
2. Load `dashboard/power_bi_dataset.csv`, click **Transform Data** to open Power Query Editor.
3. Repeat **New Source → Text/CSV** for `dashboard/model_metrics.csv` and `dashboard/feature_importance.csv`.
4. In **Power Query Editor**, verify/apply the following transformations for `power_bi_dataset`:
   - `timestamp`: **Date/Time**
   - `date`: **Date**
   - `city`, `month_name`, `day_of_week`, `season`, `aqi_category`, `data_source`: **Text**
   - `latitude`, `longitude`: **Decimal Number** (and in Model View set **Data Category** to `Latitude` and `Longitude`, with **Summarization = Don't summarize**!)
   - `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`, `us_aqi`, `actual_aqi`, `predicted_aqi`, `prediction_error`, `absolute_error`: **Decimal Number**
   - `year`, `month`, `day`, `hour`: **Whole Number**
   - `is_test_set`, `aqi_out_of_documented_range`: **True/False**
   - **Sort Month Name properly:** In Data View, select `month_name` → **Column tools → Sort by column → `month`**.
5. For `model_metrics`:
   - `r2_score`, `rmse`, `mae`: **Decimal Number**
   - `is_primary`: **True/False**
6. For `feature_importance`:
   - `importance`, `importance_pct`: **Decimal Number**
7. Click **Close & Apply**.

---

## 4. Recommended Table Relationships & Data Model

In **Model View**:
- Keep `power_bi_dataset`, `model_metrics`, and `feature_importance` as standalone analytical tables (no forced many-to-many joins are required because `model_metrics` and `feature_importance` store global evaluation summaries from the Random Forest model).
- *(Optional Enhancement)* Create a dedicated **Date Table** using DAX (`Calendar = CALENDARAUTO()`) linked `Calendar[Date] (1) -> (*) power_bi_dataset[date]` if you want time-intelligence functions across pages.
- *(Optional Enhancement)* Create a **City Lookup Table** (`Cities = DISTINCT(power_bi_dataset[city])`) linked `1 -> *` to `power_bi_dataset[city]` so City slicers sync effortlessly across Pages 1, 2, and 3.

---

## 5. Creating DAX Measures

Copy the formulas from `dashboard/dax_measures.txt` into Power BI Desktop (**Modeling → New Measure**):
- **Overview KPIs:** `[Total Records]`, `[Valid AQI Records]`, `[Out-of-Range AQI Records]`, `[Average AQI]`, `[Latest Available AQI]`, `[Most Polluted City]`, `[Least Polluted City]`, `[Unhealthy Hours Pct]`
- **Pollutant KPIs:** `[Average PM2.5]`, `[Average PM10]`, `[Average CO]`, `[Average NO2]`, `[Average SO2]`, `[Average O3]`
- **Prediction KPIs:** `[Test Actual AQI]`, `[Test Predicted AQI]`, `[RF R2 Score]`, `[RF RMSE]`, `[RF MAE]`, `[Mean Absolute Prediction Error]`, `[Mean Signed Residual]`

---

## 6. Building the 3 Dashboard Pages

### Page 1: Air Quality Overview
Use a page-level filter `aqi_out_of_documented_range = False` for AQI KPIs and visuals. The flag is retained in the dataset for auditability; AQI values outside Open-Meteo's documented 0-500 range are not included in AQI summaries.
**Top Slicer Bar:**
- **City Slicer** (Dropdown / Horizontal tile on `power_bi_dataset[city]`)
- **Date Range Slicer** (`power_bi_dataset[date]` Between slider)
- **Season Slicer** (`power_bi_dataset[season]`)

**Row 1 — 5 KPI Cards:**
1. **Latest Available AQI** → `[Latest Available AQI]`
2. **Average US AQI** → `[Average AQI]`
3. **Most Polluted City** → `[Most Polluted City]`
4. **Least Polluted City** → `[Least Polluted City]`
5. **Total Records Collected** → `[Total Records]`

**Row 2 — Core Visuals:**
- **Line Chart (Left, 60% width):** *AQI Trend Over Time* (`X-axis: date`, `Y-axis: [Average AQI]`, `Legend: city`)
- **Clustered Bar Chart (Right, 40% width):** *City-Wise Average US AQI* (`Y-axis: city`, `X-axis: [Average AQI]`, sorted descending, data labels ON)

**Row 3 — Category & Spatial Distribution:**
- **Donut / Stacked Bar Chart (Left, 45% width):** *US AQI Category Distribution* (`Legend: aqi_category`, `Values: [Valid AQI Records]`, apply US AQI category colors)
- **Map Visual (Right, 55% width):** *City Pollution Map* (`Latitude: latitude`, `Longitude: longitude`, `Legend: city`, `Bubble size: [Average AQI]`)

---

### Page 2: Pollutant Analysis
**Top Slicers:**
- **City Slicer** (`power_bi_dataset[city]`)
- **Date Slicer** (`power_bi_dataset[date]`)
- **Pollutant Selector (Optional Field Parameter):** Create a Field Parameter (**Modeling → New parameter → Fields**) containing `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, and `ozone` so users can toggle individual pollutant charts dynamically.

**Row 1 — KPI Cards:**
1. **Average PM2.5 (µg/m³)** → `[Average PM2.5]`
2. **Average PM10 (µg/m³)** → `[Average PM10]`
3. **Average CO (µg/m³)** → `[Average CO]`
4. **Average NO₂ (µg/m³)** → `[Average NO2]`
5. **Average O₃ (µg/m³)** → `[Average O3]`

**Row 2 — Individual Concentration Trends (Avoid Mixing Scales):**
- **Line Chart 1:** *Daily PM2.5 & PM10 Trend* (`X-axis: date`, `Y-axis: [Average PM2.5]`, `Secondary Y-axis: [Average PM10]`)
- **Line Chart 2:** *Monthly Pollutant Trend* (`X-axis: month_name`, `Y-axis: selected pollutant` or separate small multiples by pollutant)

**Row 3 — City Comparison & Correlation Analysis:**
- **Small Multiples Clustered Bar Chart:** *City-Wise Pollutant Comparison* (`Y-axis: city`, `Small multiples: Pollutant`, `X-axis: Concentration (µg/m³)`)
- **Scatter Plot (Correlation Analysis):** *PM2.5 vs US AQI by City* (`X-axis: pm2_5`, `Y-axis: us_aqi`, `Legend: city`, add Trend Line under Analytics pane)

---

### Page 3: AQI Prediction (Random Forest Evaluation)
> **Filter Note:** On Page 3 visuals showing `actual_aqi` vs `predicted_aqi`, apply a **Page-level or Visual-level filter** `is_test_set = True` and `aqi_out_of_documented_range = False` so only valid unseen chronological test predictions are compared.

**Row 1 — 5 Model KPI Cards:**
1. **Test Actual Mean AQI** → `[Test Actual AQI]`
2. **Test Predicted Mean AQI** → `[Test Predicted AQI]`
3. **Random Forest R² Score** → `[RF R2 Score]`
4. **Random Forest RMSE** → `[RF RMSE]`
5. **Random Forest MAE** → `[RF MAE]`

**Row 2 — Prediction Accuracy & Drivers:**
- **Line Chart (Left, 60% width):** *Actual vs Predicted US AQI Over Time* (`X-axis: timestamp` or `date`, `Y-axis: [Test Actual AQI]` in `#1D3557` and `[Test Predicted AQI]` in `#E76F51`, filter `is_test_set = True`)
- **Clustered Bar Chart (Right, 40% width):** *Random Forest Feature Importance (%)* (`Y-axis: feature_importance[display_name]`, `X-axis: feature_importance[importance_pct]`, sorted descending)

**Row 3 — Prediction Error Analysis:**
- **Clustered Bar Chart (Left, 50% width):** *Mean Absolute Error by City* (`Y-axis: city`, `X-axis: [Mean Absolute Prediction Error]`, filter `is_test_set = True`)
- **Scatter Plot (Right, 50% width):** *Actual vs Predicted AQI Residuals* (`X-axis: actual_aqi`, `Y-axis: predicted_aqi`, `Legend: city`, filter `is_test_set = True`)

---

## 7. Refreshing the Dashboard After New API Data Collection

1. Run the Python refresh pipeline from the project root:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```
   *(This incrementally fetches new hours from Open-Meteo, updates SQLite & `cleaned_air_quality.csv`, retrains/evaluates the model, and overwrites the CSVs in `dashboard/`.)*
2. Open your `.pbix` file in **Microsoft Power BI Desktop**.
3. Click **Home → Refresh**. Power BI automatically reloads the updated CSV files and updates all KPIs, visuals, and slicers.
