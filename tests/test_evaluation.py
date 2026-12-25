import numpy as np
import pandas as pd
import pytest

import evaluation as E
import tuning as T


def _res(pred, actual, model="m", start="2024-01-01", station=1):
    n = len(actual)
    return pd.DataFrame({"Model": model, "StationId": station, "Date": pd.date_range(start, periods=n),
                         "h": np.arange(1, n + 1), "Actual": actual, "Pred": pred})


def test_point_metrics_on_known_values():
    r = _res(np.array([110.0, 90.0, 50.0]), np.array([100.0, 100.0, 50.0]))
    m = E.point_metrics(r)
    assert m["MAE"] == pytest.approx(20 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(200 / 3))
    assert m["Bias"] == pytest.approx(0)
    assert m["Category acc"] == pytest.approx(100 * 2 / 3)


def test_bootstrap_interval_contains_the_mae():
    rng = np.random.default_rng(0)
    a = rng.uniform(50, 150, 120)
    r = _res(a + rng.normal(0, 10, 120), a)
    lo, hi = E.mae_ci(r, reps=500)
    mae = np.mean(np.abs(r.Pred - r.Actual))
    assert lo < mae < hi


def test_diebold_mariano_favours_the_better_model():
    rng = np.random.default_rng(1)
    a = rng.uniform(50, 150, 200)
    good = _res(a + rng.normal(0, 5, 200), a)
    bad = _res(a + rng.normal(0, 25, 200), a)
    stat, p = E.diebold_mariano(good, bad)
    assert stat < 0 and p < 0.01


def test_event_metrics():
    r = _res(np.array([150.0, 50.0, 150.0, 50.0]), np.array([150.0, 150.0, 50.0, 50.0]))
    e = E.event_metrics(r, [100]).iloc[0]
    assert e.Precision == pytest.approx(0.5) and e.Recall == pytest.approx(0.5)


def test_interval_metrics_and_conformal_calibration():
    rng = np.random.default_rng(2)
    a = rng.normal(100, 20, 2000)
    d = pd.DataFrame({"Actual": a, "Pred": 100.0, "Low": 95.0, "High": 105.0, "Observed": True})
    raw = E.interval_metrics(d)["coverage"]
    margin = T.conformal_margin(d, alpha=0.2)
    d2 = d.assign(Low=d.Low - margin, High=d.High + margin)
    assert raw < 0.5 and E.interval_metrics(d2)["coverage"] == pytest.approx(0.8, abs=0.02)


def test_ensemble_weight_finds_the_better_component():
    a = np.linspace(50, 150, 100)
    base = pd.DataFrame({"Fold": 1, "StationId": 1, "Date": pd.date_range("2024-01-01", periods=100),
                         "h": 1, "Actual": a, "Observed": True})
    s, g = base.assign(Pred=a + 1), base.assign(Pred=a + 30)
    w, curve = T.tune_ensemble_weight(s, g, 0.1)
    assert w == pytest.approx(1.0)


def test_sampled_config_respects_the_search_space():
    import optuna
    trial = optuna.trial.FixedTrial({"learning_rate": 0.05, "use_calendar": False, "use_last_year": True,
                                     "use_pollutants": True, "target": "level", "max_depth": None})
    space = {"learning_rate": {"type": "float", "low": 0.01, "high": 0.2, "log": True},
             "use_calendar": {"type": "categorical", "choices": [True, False]},
             "use_last_year": {"type": "categorical", "choices": [True, False]},
             "use_pollutants": {"type": "categorical", "choices": [True, False]},
             "target": {"type": "categorical", "choices": ["level", "resid"]},
             "max_depth": {"type": "categorical", "choices": [3, None]}}
    cfg = T.sample_config(trial, space)
    assert cfg["features"] == ["recent", "pollutants", "last_year"]
    assert cfg["target"] == "level" and cfg["params"]["early_stopping"] is False
