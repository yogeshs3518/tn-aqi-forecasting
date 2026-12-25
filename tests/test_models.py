import numpy as np
import pandas as pd
import pytest

import models as M


@pytest.fixture(scope="module")
def hist(daily):
    return daily[daily.Date <= "2024-08-31"]


@pytest.mark.parametrize("make", [M.Persistence, M.SeasonalNaive, M.Climatology,
                                  lambda: M.Sarima(period=7, default=(1, 0, 0, 0)),
                                  lambda: M.GradientBoosting(params={"max_iter": 30})])
def test_every_model_forecasts_each_station_and_day(make, hist):
    p = make().fit(hist, 14).predict(hist, 14)
    assert len(p) == hist.StationId.nunique() * 14
    assert p.Date.min() == pd.Timestamp("2024-09-01") and p.Date.max() == pd.Timestamp("2024-09-14")
    assert p.Pred.notna().all() and (p.Pred >= 0).all()


def test_horizon_can_be_shorter_than_training_horizon(hist):
    m = M.GradientBoosting(params={"max_iter": 30}).fit(hist, 14)
    assert m.predict(hist, 7).h.max() == 7


def test_intervals_contain_the_point_forecast(hist):
    m = M.GradientBoosting(params={"max_iter": 30}).fit(hist, 7, intervals=True)
    p = m.predict(hist, 7)
    assert ((p.Low <= p.Pred) & (p.Pred <= p.High)).all()
    m.conformal = 5.0
    wider = m.predict(hist, 7)
    assert (wider.High - wider.Low >= p.High - p.Low - 1e-9).all()


def test_ensemble_weights_reproduce_the_components(hist):
    s = M.Sarima(default=(1, 0, 0, 0)).fit(hist, 7)
    g = M.GradientBoosting(params={"max_iter": 30}).fit(hist, 7)
    ps, pg = s.predict(hist, 7), g.predict(hist, 7)
    np.testing.assert_allclose(M.Ensemble(s, g, 1.0).predict(hist, 7).Pred, ps.Pred)
    np.testing.assert_allclose(M.Ensemble(s, g, 0.0).predict(hist, 7).Pred, pg.Pred)


def test_feature_groups_control_the_columns():
    assert "doy_sin" not in M.feature_list(["recent"])
    assert {"doy_sin", "last_year", "PM10_m7"} <= set(M.feature_list(["recent", "calendar", "last_year", "pollutants"]))
    assert M.feature_list(["recent"])[-1] == "StationId"
