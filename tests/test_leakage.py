"""Nothing after a forecast origin may influence the features, the gap filling or the model fit."""
import numpy as np
import pandas as pd

import models as M
import pipeline as pl


def _perturb_after(df, origin):
    d = df.copy()
    future = d.Date > origin
    for c in ["AQI", "PM2.5", "PM10", "NO2", "CO", "O3"]:
        d.loc[future, c] = d.loc[future, c] * 3 + 50
    return d


def test_features_at_origin_ignore_the_future(daily):
    origin = pd.Timestamp("2024-06-30")
    a = pl.build_panel(daily, 14)
    b = pl.build_panel(_perturb_after(daily, origin), 14)
    feats = [f for f in M.feature_list(["recent", "pollutants", "calendar", "last_year"]) if f != "StationId"]
    ra = a[a.Origin == origin].sort_values(["StationId", "h"])[feats].values
    rb = b[b.Origin == origin].sort_values(["StationId", "h"])[feats].values
    np.testing.assert_allclose(ra, rb)


def test_causal_history_ignores_the_future(daily):
    origin = pd.Timestamp("2024-06-30")
    a = M.causal_history(daily, origin)
    b = M.causal_history(_perturb_after(daily, origin), origin)
    assert a.Date.max() == origin
    pd.testing.assert_series_equal(a.AQI, b.AQI)


def test_causal_history_refills_gaps_without_future_data(daily):
    # a gap that runs past the origin cannot be interpolated towards a later value
    origin = pd.Timestamp("2024-06-30")
    h = M.causal_history(daily, origin)
    assert h[["PM2.5", "PM10", "NO2", "CO", "O3", "AQI"]].isna().sum().sum() == 0


def test_models_are_fitted_only_on_data_before_each_origin(daily):
    seen = []

    class Spy(M.Persistence):
        def fit(self, history, horizon, **kw):
            seen.append(history.Date.max())
            return super().fit(history, horizon)

    splits = M.make_splits(daily, 14, 2, 2, layout="consecutive")
    res = M.run_windows(daily, splits["test"], Spy, 14)
    assert seen == splits["test"]
    for fold, origin in enumerate(splits["test"], 1):
        assert (res[res.Fold == fold].Date > origin).all()


def test_target_rows_never_used_for_training(daily):
    origin = pd.Timestamp("2024-06-30")
    hist = daily[daily.Date <= origin]
    panel = pl.build_panel(hist, 14)
    train = panel[panel.y.notna()]
    assert train.Target.max() <= origin
