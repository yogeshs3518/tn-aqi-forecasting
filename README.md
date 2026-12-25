# Air Quality Index Analysis and Forecasting for Tamil Nadu

Daily Air Quality Index (AQI) calculation, exploratory analysis and 28 day forecasting for 12 Continuous Ambient Air Quality Monitoring stations in Tamil Nadu, India, using two years of pollutant data (January 2023 to December 2024). The pipeline runs on **Azure Machine Learning** and the results are served by a public **Streamlit dashboard on Azure App Service**.

**Live dashboard:** `https://<your-app-name>.azurewebsites.net` (replace after deployment)

![Mean AQI by station](reports/figures/mean_aqi_by_station.png)

## Cloud architecture

```mermaid
flowchart LR
    D[("Station data<br/>(data asset)")] --> P["Prepare"]
    P --> M1["GB v1"]
    P --> M2["SARIMA"]
    P --> M3["GB final"]
    M2 --> E["Ensemble"]
    M3 --> E
    M1 --> S["Select best +<br/>register model"]
    M2 --> S
    M3 --> S
    E --> S
    S --> B[("Blob Storage<br/>results")]
    B --> W["Streamlit dashboard<br/>Azure App Service"]
    W -- "admin: upload data,<br/>submit new run" --> P
```

- **Azure ML pipeline** in which each forecasting model runs as its own step, on a compute cluster that scales to zero
- **MLflow tracking** of MAE, RMSE, category accuracy and per-window error for every model
- **Model registry:** the candidate with the lowest validation MAE is registered as `aqi-forecaster`, with its model card and test scores, packaged so it can forecast from any new daily history
- **Blob Storage** holds the results for each run plus the latest set the dashboard reads
- **App Service** hosts the dashboard; it reads results with a managed identity (no keys in the app), and the password-protected Run tab submits new pipeline jobs with uploaded station files

Setup guides: [docs/AZURE_ML_STUDIO_GUIDE.md](docs/AZURE_ML_STUDIO_GUIDE.md) (step by step in Azure ML studio) or [docs/AZURE_DEPLOYMENT.md](docs/AZURE_DEPLOYMENT.md) (one script).

## Project overview

The raw data contains daily average concentrations of five pollutants (PM2.5, PM10, NO2, CO and O3) for each station, but no AQI. The project:

1. **Cleans the data**: checks coverage, removes an invalid analyser reading and fills missing values station by station.
2. **Calculates the AQI**: uses the CPCB National AQI method (sub-index per pollutant, overall AQI = highest sub-index), along with the dominant pollutant and the AQI category.
3. **Explores the data**: station differences, Chennai vs the rest of the state, seasonality, dominant pollutants, festival spikes and time series properties.
4. **Forecasts AQI 28 days ahead**: tunes SARIMA, gradient boosting and an ensemble on seasonal validation windows, selects on validation, evaluates once on held-out test windows against baselines, then forecasts January 2025.
5. **Presents the results**: an interactive dashboard with station history, comparisons, forecasts and an AQI calculator, plus a page that reruns the whole pipeline (optionally on uploaded station files).

## Stations

| Id | Station | Region | | Id | Station | Region |
|---|---|---|---|---|---|---|
| 1 | Alandur | Chennai | | 7 | Ramanathapuram | Rest of TN |
| 2 | Crescent Chengalpattu | Rest of TN | | 8 | Royapuram | Chennai |
| 3 | Kodungaiyur | Chennai | | 9 | Salem | Rest of TN |
| 4 | Manali | Chennai | | 10 | Tirupur | Rest of TN |
| 5 | Ooty | Rest of TN | | 11 | Velachery | Chennai |
| 6 | Perungudi | Chennai | | 12 | Vellore | Rest of TN |

## Repository structure

```
tn-aqi-forecasting/
|-- data/
|   |-- raw/                      12 station files (one CSV per station)
|   `-- processed/
|       |-- tn_aqi_daily.csv          cleaned data + AQI
|       |-- backtest_predictions.csv  model predictions for the test windows
|       |-- model_comparison.csv      validation and test scores per model
|       |-- model_card.md, evaluation.json, *_metrics.csv   evaluation report
|       `-- forecast.csv              forecast from the best model
|-- notebooks/
|   |-- 01_data_preparation.ipynb     quality checks, imputation, AQI calculation
|   |-- 02_eda.ipynb                  exploratory analysis
|   `-- 03_forecasting.ipynb          evaluation design, tuning, selection, test evaluation, forecast
|-- src/
|   |-- aqi.py                        shared functions (loading, cleaning, CPCB AQI)
|   |-- pipeline.py                   whole pipeline as functions + command line
|   |-- config.yaml                   training, tuning and evaluation settings
|   |-- models.py                     models, time splits, leakage-free windows
|   |-- tuning.py                     Optuna, SARIMA order search, ensemble weight, conformal intervals
|   |-- evaluation.py                 test metrics, bootstrap CIs, Diebold-Mariano, model card
|   |-- steps.py                      Azure ML step entry points
|   |-- aml_*.yml                     the seven Azure ML pipeline components
|   |-- azure_jobs.py                 build, submit and track Azure ML pipeline jobs
|   `-- storage.py                    results from local files or Blob Storage
|-- azureml/                          environment, pipeline.yml, submit_pipeline.py
|-- deploy/                           Azure setup, deployment and teardown scripts
|-- docs/                             Azure ML studio guide and scripted deployment guide
|-- app/
|   `-- streamlit_app.py              dashboard
|-- reports/
|   |-- figures/                      key charts
|   `-- model_comparison.csv
|-- tests/                            pytest suite (AQI maths, leakage, splits, models, evaluation, end-to-end)
|-- .github/workflows/ci.yml          lint + tests + Azure ML definition checks on every push
|-- requirements.txt                  dashboard, pipeline and Azure client
|-- requirements-dev.txt              adds pytest and ruff
`-- requirements-notebooks.txt        adds Jupyter and matplotlib
```

## How to run

There are four ways to run the project. The first three run on your own machine and write to `data/processed/`; the fourth runs on Azure.

**1. Dashboard (recommended)**

```bash
git clone https://github.com/yogeshs3518/tn-aqi-forecasting.git
cd tn-aqi-forecasting
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The browser opens at `http://localhost:8501`. The processed results are already included, so every tab works straight away. The **Run pipeline** tab reruns everything from the raw files:

- choose the bundled station files, upload your own station CSVs, or combine both
- set the forecast horizon (7 to 28 days), the number of test windows, the number of Optuna trials and whether to include SARIMA
- press **Run pipeline** to clean the data, tune and evaluate every model, pick the best one and forecast (about 10 to 20 minutes on a laptop with the default settings; fewer trials or no SARIMA is faster)
- download the forecast, daily AQI and model comparison as CSV files

Uploaded files need one station per file with the columns `StationId, Date, PM2.5, PM10, NO2, CO, O3` (daily means, CO in mg/m3, the rest in ug/m3) and at least 120 days of data. Files are checked before the run starts.

**2. Command line**

```bash
python src/pipeline.py                         # default: 28 day horizon, 4 windows, with SARIMA
python src/pipeline.py --horizon 14 --no-sarima   # skips SARIMA and the ensemble
python src/pipeline.py --raw path/to/csvs --out path/to/output
```

**3. Notebooks (Google Colab or Jupyter)**

Open the notebooks in order (01, 02, 03). On Colab the first cell clones this repository and sets the paths, so no upload is needed. The notebooks explain each step and include the analysis and the model ablation that the pipeline does not repeat.

**4. Azure ML and App Service**

```bash
az login
ADMIN_PASSWORD='choose-a-password' bash deploy/setup_azure.sh   # one time: creates everything and starts the first run
python azureml/submit_pipeline.py --wait                         # later runs
```

Or do the same in the browser with [docs/AZURE_ML_STUDIO_GUIDE.md](docs/AZURE_ML_STUDIO_GUIDE.md). Details: [docs/AZURE_DEPLOYMENT.md](docs/AZURE_DEPLOYMENT.md).

Results can differ by a few tenths of an MAE point between library versions; the model ranking stays the same.

## Method

### Data preparation

- 12 stations x 731 days = 8,772 station-days, no missing dates. About 14% of pollutant values are missing, mostly as whole-day station outages. Crescent Chengalpattu and Vellore are the most affected (about two thirds of days have at least one gap).
- Missing values are filled per station in four steps: linear interpolation for gaps of up to 7 days, PM2.5 from PM10 (or the reverse) using the station's median ratio, the station's calendar month median, and finally the station median. Every filled value is flagged.
- A PM2.5 reading of 995 ug/m3 (the analyser ceiling) is treated as missing.

![Missing data calendar](reports/figures/missing_data_calendar.png)

### AQI calculation

Sub-indices follow the CPCB breakpoints for each pollutant, and the AQI is the maximum sub-index. The published bands have small gaps (for example PM2.5 30 and 31), so the bands are joined at their upper limits to make sure every daily mean maps to a value. CO and O3 use daily means because 8 hour maxima are not available.

| AQI | Category |
|---|---|
| 0-50 | Good |
| 51-100 | Satisfactory |
| 101-200 | Moderate |
| 201-300 | Poor |
| 301-400 | Very Poor |
| 401-500 | Severe |

## Key findings from the EDA

- **Alandur (mean AQI 110) and Crescent Chengalpattu (108)** are the most polluted stations. Ramanathapuram (51) and Ooty (54) are the cleanest.
- **PM10 sets the AQI on 58% of station-days.** The exceptions are Manali (CO, an industrial area), Salem (NO2) and Alandur (mixed). On days with AQI above 100, combustion pollutants (PM2.5, NO2, CO) take a bigger share.
- **Chennai is worst in winter (December to February)**, while inland and hill stations are worst in summer. The south-west monsoon months have the cleanest air.
- **2024 was cleaner than 2023 at 9 of 12 stations.**
- **Bhogi and Deepavali cause one-day spikes** at almost every station, with AQI on Deepavali reaching 2 to 5.6 times the two-week baseline.

![Monthly heatmap](reports/figures/monthly_heatmap.png)
![Festival spikes](reports/figures/festival_spikes.png)

## Forecasting

**Task:** forecast each station's daily AQI for the next 28 days, using only information available on the forecast day.

### Evaluation design

| | |
|---|---|
| **Test** | the last four 28-day windows (11 Sep to 31 Dec 2024); scored once, never used for any decision |
| **Validation** | six 28-day windows spread evenly from Sep 2023 to Sep 2024, so every season is represented; all tuning and the model choice happen here |
| **Training** | expanding window: each window is forecast by a model fitted only on data before it |
| **Leakage control** | gaps are refilled before every window using only earlier data; only days with all readings measured are scored |

![Evaluation design](reports/figures/evaluation_design.png)

An earlier version tuned on the four windows just before the test period. Those were all calm monsoon months, and the settings did not transfer to the polluted post-monsoon test period. Spreading the validation windows over the year fixed this, and the validation ranking of the models now matches their test ranking.

### Models (each one is a separate Azure ML pipeline step)

| Model | How it is fitted and tuned |
|---|---|
| Gradient boosting (v1) | first version: all feature groups, hand-picked settings; kept untuned as a reference |
| SARIMA | (p,0,q)(P,0,Q)[7] on log AQI; order chosen per station by AIC from 36 candidates |
| Gradient boosting (final) | global HistGradientBoostingRegressor (direct multi-horizon). Optuna (TPE sampler, median pruner, 40 trials) searches learning rate, trees, tree size, regularisation, feature subsampling, feature groups and target type; 80% interval from quantile models with conformal calibration |
| Ensemble | weighted SARIMA + final boosting; weight tuned on validation |

The candidate with the lowest validation MAE is selected and registered. Simple baselines (persistence, 7-day seasonal naive, same week last year) are scored as yardsticks only.

### Results on the test windows

| Model | Validation MAE | Test MAE (95% CI) | RMSE | MASE | vs persistence |
|---|---|---|---|---|---|
| **Ensemble (selected)** | **21.9** | **25.1** (20.4 to 30.7) | 37.6 | 0.98 | **+8.4%** |
| Gradient boosting (final) | 21.9 | 25.3 (20.6 to 30.9) | 37.8 | 0.99 | +7.7% |
| SARIMA | 22.8 | 25.7 (21.1 to 31.2) | 38.2 | 0.98 | +6.5% |
| Gradient boosting (v1) | 25.1 | 28.9 (23.7 to 36.2) | 42.1 | 1.13 | -5.3% |
| Baseline: persistence | | 27.5 (21.8 to 34.9) | 41.9 | 1.08 | 0 |
| Baseline: seasonal naive (7) | | 34.8 | 54.2 | 1.34 | -26.7% |
| Baseline: same week last year | | 36.2 | 50.0 | 1.40 | -31.9% |

![Test error with confidence intervals](reports/figures/test_error_with_ci.png)

MAE is in AQI points, on 1,099 measured station-days per model. The confidence intervals come from a 7-day block bootstrap. The 80% interval covers 76% of test days.

**What the numbers say**
- **Tuning works.** The tuned boosting model is 12% more accurate than the untuned v1, and the tuned models beat every baseline.
- **The gain over persistence is modest and not statistically significant** (Diebold-Mariano p = 0.39 for the selected model). Without weather inputs, two years of pollutant history does not carry much more information than the last observed day.
- **High-pollution days are the weak point.** Days above AQI 200 are not predicted by any model, and the forecasts are biased low in the post-monsoon months. Weather data is the most promising next step.

![Optuna history](reports/figures/optuna_history.png)
![Error by horizon](reports/figures/error_by_horizon.png)
![January 2025 forecast](reports/figures/forecast_jan_2025.png)

The full analysis, including the Optuna history, setting importance, horizon and station breakdowns, and interval coverage, is in `notebooks/03_forecasting.ipynb`. The registered model's card is in `data/processed/model_card.md`.

## Dashboard

`streamlit run app/streamlit_app.py`

- **Station history:** daily AQI with category bands, monthly sub-index by pollutant, days per category, optional marking of imputed days
- **Compare stations:** mean AQI ranking and month-by-station heatmap for any date range
- **Forecast:** forecast with a calibrated 80% interval, festival days marked, and test-window accuracy per model
- **Model evaluation:** the selected model's test scores with confidence intervals, comparison with baselines, error by horizon, high-pollution day detection and the model card
- **AQI calculator:** enter pollutant concentrations to get the sub-indices, AQI and category
- **Run pipeline:** rerun the full pipeline on the bundled or uploaded data with your own settings. Locally it runs inside the app; on Azure it submits an Azure ML pipeline job and needs the admin password

## Limitations and future work

- Only two years of data, so each season is seen once or twice and test confidence intervals are wide.
- No meteorological data. Wind, rainfall, temperature and boundary layer height drive most daily variation and are the most promising addition; without them the forecasts improve on persistence only modestly.
- Daily means are used for CO and O3 instead of 8 hour maxima.
- Imputed values affect results at Crescent Chengalpattu and Vellore.

## Data source

Daily averaged pollutant data for Tamil Nadu monitoring stations from the Central Pollution Control Board (CPCB) monitoring network. AQI breakpoints follow the CPCB National Air Quality Index.

## Author

Yogesh Sajith Kumar ([GitHub](https://github.com/yogeshs3518))
