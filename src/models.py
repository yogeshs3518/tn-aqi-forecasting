"""Forecasting models, time-series splits and leakage-free backtesting.

Every model has the same interface:
    fit(history, horizon)      learn from daily data up to the last date in `history`
    predict(history, horizon)  forecast the next `horizon` days for every station in `history`

`history` is the daily table from the prepare step (StationId, Station, Date, AQI and the
pollutant columns). predict returns one row per station and day: StationId, Date, h, Pred.
Gradient boosting fitted with intervals also returns Low and High.

Because fit and predict only look at `history`, the same objects are used for validation
and test windows, for the final forecast, and inside the registered MLflow model.

Leakage control: the processed data was gap-filled using the whole series. Before each
window, `causal_history` puts the original gaps back and fills them again using only
data up to the window's origin. Scores only count days whose readings were measured.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

import aqi
import pipeline as pl

warnings.filterwarnings("ignore")

MODEL_KEYS = ["gb_v1", "sarima", "gb_final"]          # each one is a separate pipeline step
CANDIDATES = MODEL_KEYS + ["ensemble"]
BASELINE_KEYS = ["persistence", "seasonal_naive", "climatology"]
DISPLAY = {
    "gb_v1": "Gradient boosting (v1)",
    "sarima": "SARIMA",
    "gb_final": "Gradient boosting (final)",
    "ensemble": "Ensemble (SARIMA + GB final)",
    "persistence": "Baseline: persistence",
    "seasonal_naive": "Baseline: seasonal naive (7)",
    "climatology": "Baseline: same week last year",
}
KEY_FROM_DISPLAY = {v: k for k, v in DISPLAY.items()}

# feature groups for gradient boosting, in a fixed column order
FEATURE_GROUPS = {
    "recent": [f"lag{k}" for k in range(7)] + ["mean7", "mean28", "std7"],
    "pollutants": ["PM2.5_m7", "PM10_m7", "NO2_m7", "CO_m7"],
    "last_year": ["last_year"],
    "calendar": ["doy_sin", "doy_cos", "month"],
    "always": ["dow", "festival", "after_festival", "h", "StationId"],
}
GROUP_ORDER = ["recent", "pollutants", "last_year", "calendar", "always"]
HGB_PARAMS = {"max_iter", "learning_rate", "max_leaf_nodes", "max_depth", "min_samples_leaf",
              "l2_regularization", "max_features", "early_stopping"}


def feature_list(groups):
    groups = set(groups) | {"always"}
    return [f for g in GROUP_ORDER if g in groups for f in FEATURE_GROUPS[g]]


# ---------------------------------------------------------------- splits and history
def make_splits(df, horizon, n_val, n_test, min_train_days=180, layout="spread"):
    """Expanding-window origins.

    Test windows are the last n_test x horizon days. Validation windows end before the test
    period and are either the n_val windows just before it ('consecutive') or spread evenly
    between `min_train_days` after the start of the data and the test period ('spread'), so
    that validation covers every season and not only the months just before the test windows.
    """
    last = df.Date.max()
    test = [last - pd.Timedelta(days=horizon * k) for k in range(n_test, 0, -1)]
    first_allowed = df.Date.min() + pd.Timedelta(days=min_train_days)
    last_allowed = test[0] - pd.Timedelta(days=horizon)
    if layout == "consecutive":
        val = [test[0] - pd.Timedelta(days=horizon * k) for k in range(n_val, 0, -1)]
    else:
        span = (last_allowed - first_allowed).days
        if n_val > 1 and span / (n_val - 1) < horizon:
            raise ValueError("Validation windows would overlap: use fewer windows or the consecutive layout.")
        step = span / (n_val - 1) if n_val > 1 else 0
        val = [last_allowed - pd.Timedelta(days=round(step * k)) for k in range(n_val - 1, -1, -1)]
    if val[0] < first_allowed:
        raise ValueError(f"Not enough history: the first validation origin needs {min_train_days} days before it.")
    return {"val": val, "test": test}


def causal_history(df, origin):
    """Data up to `origin`, with gaps refilled using only data up to `origin`."""
    h = df[df.Date <= origin].copy()
    flags = [f"imp_{p}" for p in aqi.POLLUTANTS]
    if not set(flags).issubset(h.columns):
        return h
    for p in aqi.POLLUTANTS:
        h.loc[h[f"imp_{p}"].astype(bool), p] = np.nan
    keep = [c for c in h.columns if not (c.startswith("SI_") or c.startswith("imp_"))
            and c not in ("AQI", "Dominant", "Category", "n_imputed")]
    out = aqi.compute_aqi(aqi.clean(h[keep]))
    return out.sort_values(["StationId", "Date"]).reset_index(drop=True)


def observed_targets(df):
    """Series indexed by (StationId, Date): actual AQI and whether all readings were measured."""
    d = df.set_index(["StationId", "Date"])
    observed = d["n_imputed"] == 0 if "n_imputed" in d else pd.Series(True, index=d.index)
    return d["AQI"], observed


def _wide(history):
    return history.pivot(index="Date", columns="StationId", values="AQI").asfreq("D")


def _future(last, horizon):
    return pd.date_range(last + pd.Timedelta(days=1), periods=horizon)


def _frame(rows):
    return pd.DataFrame(rows, columns=["StationId", "Date", "h", "Pred"])


# ---------------------------------------------------------------- models
class BaseModel:
    key = ""
    horizon = 28

    @property
    def name(self):
        return DISPLAY[self.key]

    def fit(self, history, horizon, **kw):
        self.horizon = horizon
        return self

    def predict(self, history, horizon=None):
        raise NotImplementedError


class Persistence(BaseModel):
    key = "persistence"

    def predict(self, history, horizon=None):
        h = horizon or self.horizon
        rows = []
        for sid, s in _wide(history).items():
            s = s.dropna()
            rows += [(sid, d, i, s.iloc[-1]) for i, d in enumerate(_future(s.index[-1], h), 1)]
        return _frame(rows)


class SeasonalNaive(BaseModel):
    key = "seasonal_naive"

    def predict(self, history, horizon=None):
        h = horizon or self.horizon
        rows = []
        for sid, s in _wide(history).items():
            s = s.dropna()
            vals = np.resize(s.iloc[-7:].values, h)
            rows += [(sid, d, i, v) for i, (d, v) in enumerate(zip(_future(s.index[-1], h), vals), 1)]
        return _frame(rows)


class Climatology(BaseModel):
    """7-day centred mean around the same date 364 days earlier (same weekday)."""
    key = "climatology"

    def predict(self, history, horizon=None):
        h = horizon or self.horizon
        wide = _wide(history)
        ly = wide.rolling(7, center=True, min_periods=4).mean()
        rows = []
        for sid in wide.columns:
            last = wide[sid].dropna().index[-1]
            dates = _future(last, h)
            vals = ly[sid].reindex(dates - pd.Timedelta(days=364)).values
            rows += [(sid, d, i, v) for i, (d, v) in enumerate(zip(dates, vals), 1)]
        return _frame(rows)


class Sarima(BaseModel):
    """SARIMA(p,0,q)(P,0,Q)[7] with a constant on log AQI; order and parameters per station."""
    key = "sarima"

    def __init__(self, orders=None, period=7, default=(1, 1, 1, 1)):
        self.orders = dict(orders or {})   # StationId -> (p, q, P, Q)
        self.period = period
        self.default = tuple(default)

    def spec(self, series, order):
        p, q, P, Q = order
        return SARIMAX(np.log(series), order=(p, 0, q), seasonal_order=(P, 0, Q, self.period), trend="c",
                       enforce_stationarity=False, enforce_invertibility=False)

    def fit(self, history, horizon, **kw):
        super().fit(history, horizon)
        self.params = {}
        for sid, s in _wide(history).items():
            order = tuple(self.orders.get(sid, self.default))
            self.params[sid] = (order, np.asarray(fit_sarimax(self.spec(s.dropna(), order)).params))
        return self

    def predict(self, history, horizon=None):
        h = horizon or self.horizon
        rows = []
        for sid, s in _wide(history).items():
            if sid not in self.params:
                continue
            s = s.dropna()
            order, params = self.params[sid]
            vals = np.exp(self.spec(s, order).filter(params).forecast(h).values)
            rows += [(sid, d, i, v) for i, (d, v) in enumerate(zip(_future(s.index[-1], h), vals), 1)]
        return _frame(rows)


def fit_sarimax(model):
    try:
        return model.fit(disp=False, maxiter=200)
    except TypeError:  # some statsmodels/scipy pairs break the default L-BFGS call
        return model.fit(disp=False, maxiter=200, method="bfgs")


class GradientBoosting(BaseModel):
    """Global HistGradientBoostingRegressor on all stations (direct multi-horizon).

    features: list of feature groups ('recent', 'pollutants', 'calendar', 'last_year')
    target:   'level' = log AQI on the target day, 'resid' = change from the recent 7-day mean
    params:   HistGradientBoostingRegressor settings
    """

    def __init__(self, key="gb_final", features=("recent", "pollutants"), target="resid", params=None,
                 seed=42, alpha=0.2):
        self._key = key
        self.groups = list(features)
        self.features = feature_list(self.groups)
        self.target = target
        self.params = {k: v for k, v in (params or {}).items() if k in HGB_PARAMS}
        self.params.setdefault("early_stopping", False)
        self.seed = seed
        self.alpha = alpha
        self.conformal = 0.0      # interval widening learned on validation (conformal calibration)
        self.intervals = False

    @property
    def key(self):
        return self._key

    def _model(self, loss="squared_error", quantile=None):
        p = dict(self.params, random_state=self.seed,
                 categorical_features=[self.features.index("StationId")])
        if loss == "quantile":
            p.update(loss="quantile", quantile=quantile)
        return HistGradientBoostingRegressor(**p)

    def _y(self, rows):
        return rows.y - rows.mean7 if self.target == "resid" else rows.y

    def _inv(self, raw, rows):
        offset = rows["mean7"].values if self.target == "resid" else 0
        return np.expm1(raw + offset)

    def fit_panel(self, train, intervals=False):
        self.point = self._model().fit(train[self.features], self._y(train))
        self.intervals = intervals
        if intervals:
            self.low = self._model("quantile", self.alpha / 2).fit(train[self.features], self._y(train))
            self.high = self._model("quantile", 1 - self.alpha / 2).fit(train[self.features], self._y(train))
        return self

    def fit(self, history, horizon, intervals=False, panel=None):
        super().fit(history, horizon)
        panel = pl.build_panel(history, horizon) if panel is None else panel
        return self.fit_panel(panel[panel.y.notna()], intervals)

    def predict_rows(self, rows):
        out = pd.DataFrame({"StationId": rows.StationId.values, "Date": rows.Target.values,
                            "h": rows.h.values, "Pred": self._inv(self.point.predict(rows[self.features]), rows)})
        if self.intervals:
            lo = self._inv(self.low.predict(rows[self.features]), rows) - self.conformal
            hi = self._inv(self.high.predict(rows[self.features]), rows) + self.conformal
            out["Low"] = np.clip(np.minimum(lo, out.Pred), 0, None)
            out["High"] = np.maximum(hi, out.Pred)
        return out

    def predict(self, history, horizon=None, panel=None):
        h = horizon or self.horizon
        if panel is None:
            keep = 400 if "last_year" in self.groups else 60   # enough history for every feature
            tail = history.sort_values(["StationId", "Date"]).groupby("StationId").tail(keep)
            panel = pl.build_panel(tail, h)
            last = tail.groupby("StationId").Date.max()
        else:
            last = history.groupby("StationId").Date.max()
        rows = panel[(panel.Origin == panel.StationId.map(last)) & (panel.h <= h)]
        return self.predict_rows(rows)


class Ensemble(BaseModel):
    """weight * SARIMA + (1 - weight) * gradient boosting (final)."""
    key = "ensemble"

    def __init__(self, sarima=None, gbm=None, weight=0.5):
        self.sarima, self.gbm, self.weight = sarima, gbm, float(weight)
        self.horizon = getattr(gbm, "horizon", 28)

    def predict(self, history, horizon=None):
        a = self.sarima.predict(history, horizon)
        b = self.gbm.predict(history, horizon)
        m = a.merge(b[["StationId", "Date", "h", "Pred"]], on=["StationId", "Date", "h"], suffixes=("_s", "_g"))
        out = m[["StationId", "Date", "h"]].copy()
        out["Pred"] = self.weight * m.Pred_s + (1 - self.weight) * m.Pred_g
        return out


BASELINES = {"persistence": Persistence, "seasonal_naive": SeasonalNaive, "climatology": Climatology}


def gb_from_config(key, cfg, seed=42):
    """Gradient boosting model from a config block (gb_v1) or tuned settings (gb_final)."""
    return GradientBoosting(key=key, features=cfg["features"], target=cfg["target"],
                            params=cfg["params"], seed=seed, alpha=cfg.get("alpha", 0.2))


# ---------------------------------------------------------------- running windows
def run_windows(df, origins, make_model, horizon, histories=None, fit_kwargs=None, progress=None, label=""):
    """Fit a fresh model at each origin on leakage-free history and forecast the window.

    Returns one row per window, station and day with Actual and Observed (measured target)."""
    actual, observed = observed_targets(df)
    parts = []
    for i, origin in enumerate(origins, 1):
        if progress:
            progress((i - 1) / len(origins), f"{label}: window {i}/{len(origins)}")
        hist = histories[origin] if histories is not None else causal_history(df, origin)
        model = make_model().fit(hist, horizon, **(fit_kwargs or {}))
        p = model.predict(hist, horizon)
        p["Fold"] = i
        p["Origin"] = origin
        parts.append(p)
    res = pd.concat(parts, ignore_index=True)
    idx = pd.MultiIndex.from_frame(res[["StationId", "Date"]])
    res["Actual"] = actual.reindex(idx).values
    res["Observed"] = observed.reindex(idx).fillna(False).values.astype(bool)
    return res.dropna(subset=["Actual", "Pred"]).reset_index(drop=True)


def scored(res, observed_only=True):
    return res[res.Observed] if observed_only and "Observed" in res else res


def forecast_table(model, df, horizon, band=None):
    """Forecast in the dashboard's format. band: predictions with Low/High for the 80% interval."""
    p = model.predict(df, horizon)
    if band is not None and "Low" in band and "Low" not in p:
        p = p.merge(band[["StationId", "Date", "Low", "High"]], on=["StationId", "Date"], how="left")
    if "Low" not in p:
        p["Low"], p["High"] = np.nan, np.nan
    p["Low"] = np.fmin(p.Low, p.Pred)
    p["High"] = np.fmax(p.High, p.Pred)
    names = df.drop_duplicates("StationId").set_index("StationId").Station
    out = pd.DataFrame({
        "StationId": p.StationId, "Station": p.StationId.map(names), "Date": p.Date, "h": p.h,
        "AQI_forecast": p.Pred.round(1), "AQI_low": p.Low.round(1), "AQI_high": p.High.round(1),
    })
    out["Category"] = aqi.aqi_category(out.AQI_forecast).values
    out["Model"] = model.name
    return out.sort_values(["StationId", "h"]).reset_index(drop=True)


# ---------------------------------------------------------------- MLflow wrapper
try:
    import mlflow.pyfunc

    warnings.filterwarnings("ignore", message=".*type hints.*")

    class AqiForecaster(mlflow.pyfunc.PythonModel):
        """Registered model. Input: daily history (StationId, Date, AQI, PM2.5, PM10, NO2, CO).
        Output: forecast for the next `horizon` days per station (StationId, Date, h, Pred)."""

        def load_context(self, context):
            import joblib
            self.model = joblib.load(context.artifacts["model"])

        def predict(self, context, model_input, params=None):
            df = model_input.copy()
            df["Date"] = pd.to_datetime(df["Date"])
            for c in ["AQI", "PM2.5", "PM10", "NO2", "CO"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            if "Station" not in df:
                df["Station"] = df.StationId.map(aqi.STATIONS).fillna(df.StationId.astype(str))
            h = int((params or {}).get("horizon", self.model.horizon))
            return self.model.predict(df, h)
except ImportError:  # mlflow is optional outside Azure ML
    AqiForecaster = None
