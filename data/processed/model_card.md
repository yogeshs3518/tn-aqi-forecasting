# Model card: aqi-forecaster

## Overview
- **Selected model:** Ensemble (SARIMA + GB final) (lowest validation MAE among the candidates)
- **Task:** forecast daily CPCB AQI for each monitoring station, 28 days ahead from the last observed day
- **Input:** daily history with StationId, Date, AQI, PM2.5, PM10, NO2, CO (at least 60 days; about a year if last-year features are used)
- **Output:** one forecast per station and day (StationId, Date, h, Pred)

## Data
- 12 stations, 2023-01-01 to 2024-12-31, 8,772 station-days; 25% of days have at least one imputed reading
- Gaps are refilled before every window using only data up to that window (no look-ahead)
- Scores count only days whose readings were all measured

## Evaluation design
- Validation windows (tuning and model choice): 2023-09-08, 2023-11-15, 2024-01-22, 2024-03-30, 2024-06-06, 2024-08-13 + 28 days each
- Test windows (scored once): 2024-09-10, 2024-10-08, 2024-11-05, 2024-12-03 + 28 days each
- Expanding window: each window is forecast by a model fitted only on data before it

## Test results
- MAE 25.14 AQI points (95% CI 20.39 to 30.65), RMSE 37.58, MASE 0.98, bias -9.12
- AQI category accuracy 48.0% (within one category: 93.8%)
- Skill vs best baseline (Baseline: persistence): 8.4% lower MAE (Diebold-Mariano p = 0.393)
- Days above AQI 100: precision 0.58, recall 0.10 (187 such days in the test windows)
- Days above AQI 200: precision n/a, recall 0.00 (19 such days in the test windows)
- 80% interval (gradient boosting quantiles, conformally calibrated): coverage 76.2%, mean width 68.5 AQI points

## All candidates and baselines (test windows)

| Model | Role | Validation MAE | Test MAE | 95% CI | RMSE | MASE |
|---|---|---|---|---|---|---|
| Ensemble (SARIMA + GB final) | candidate | 21.92 | 25.14 | 20.39 to 30.65 | 37.58 | 0.98 |
| Gradient boosting (final) | candidate | 21.93 | 25.34 | 20.56 to 30.93 | 37.77 | 0.99 |
| SARIMA | candidate | 22.78 | 25.66 | 21.10 to 31.19 | 38.21 | 0.98 |
| Gradient boosting (v1) | candidate | 25.12 | 28.91 | 23.71 to 36.20 | 42.11 | 1.13 |
| Baseline: persistence | baseline | n/a | 27.45 | 21.77 to 34.87 | 41.92 | 1.08 |
| Baseline: seasonal naive (7) | baseline | n/a | 34.78 | 27.87 to 41.86 | 54.18 | 1.34 |
| Baseline: same week last year | baseline | n/a | 36.20 | 30.10 to 43.36 | 50.03 | 1.40 |

## Settings

```
{'gb_final': {'features': ['recent', 'last_year'], 'target': 'level', 'params': {'learning_rate': 0.018550398055174885, 'max_iter': 500, 'max_leaf_nodes': 8, 'max_depth': 4, 'min_samples_leaf': 152, 'l2_regularization': 0.16415633258127493, 'max_features': 0.5417087414660788, 'early_stopping': False}, 'alpha': 0.2}, 'sarima_orders_test': {1: [1, 1, 1, 1], 2: [1, 2, 1, 1], 3: [1, 0, 1, 1], 4: [2, 2, 1, 1], 5: [2, 0, 1, 0], 6: [2, 2, 0, 1], 7: [2, 0, 1, 0], 8: [2, 2, 1, 1], 9: [2, 2, 1, 0], 10: [2, 1, 0, 0], 11: [1, 1, 0, 0], 12: [1, 2, 1, 1]}, 'ensemble_weight_sarima': 0.1, 'conformal_margin': 3.3295172648441707}
```

## Limitations
- Two years of data: seasonal patterns are learned from a single repeat
- No weather inputs, which drive much of the day-to-day variation
- CO and O3 use daily means rather than the 8-hour maxima in the CPCB method
- Festival spikes (Bhogi, Deepavali) are under-predicted even with the festival feature
- Stations with many gaps (Crescent Chengalpattu, Vellore) have fewer measured test days