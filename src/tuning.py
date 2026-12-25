"""Hyperparameter tuning. Everything here only ever sees the validation windows.

    tune_gradient_boosting  Optuna (TPE sampler + median pruner) over model settings,
                            feature groups and target type; objective = mean validation MAE
    select_sarima_orders    per-station (p, q, P, Q) by AIC on the training history
    tune_ensemble_weight    SARIMA / boosting weight that minimises validation MAE
    conformal_margin        widening for the 80% interval so validation coverage reaches 80%
"""

import itertools
import warnings

import numpy as np
import pandas as pd

import models as M
import pipeline as pl

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- gradient boosting
class WindowCache:
    """Leakage-free histories, feature panels and target rows for a set of origins, built once."""

    def __init__(self, df, origins, horizon, histories=None):
        self.origins = list(origins)
        self.horizon = horizon
        actual, observed = M.observed_targets(df)
        self.windows = []
        for origin in self.origins:
            hist = histories[origin] if histories else M.causal_history(df, origin)
            panel = pl.build_panel(hist, horizon)
            train = panel[panel.y.notna()]
            last = hist.groupby("StationId").Date.max()
            test = panel[panel.Origin == panel.StationId.map(last)]
            idx = pd.MultiIndex.from_frame(test[["StationId", "Target"]])
            y = actual.reindex(idx).values
            obs = observed.reindex(idx).fillna(False).values.astype(bool) & ~np.isnan(y)
            self.windows.append({"origin": origin, "hist": hist, "train": train, "test": test,
                                 "y": y, "observed": obs})


def sample_config(trial, space):
    """Turn the search space in config.yaml into one sampled configuration."""
    values = {}
    for name, spec in space.items():
        t = spec["type"]
        if t == "float":
            values[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif t == "int":
            kw = {"log": spec.get("log", False)}
            if "step" in spec and not kw["log"]:
                kw["step"] = spec["step"]
            values[name] = trial.suggest_int(name, spec["low"], spec["high"], **kw)
        else:
            values[name] = trial.suggest_categorical(name, spec["choices"])
    return config_from_values(values)


def config_from_values(values):
    groups = ["recent"]
    if values.get("use_pollutants", True):
        groups.append("pollutants")
    if values.get("use_calendar", False):
        groups.append("calendar")
    if values.get("use_last_year", False):
        groups.append("last_year")
    params = {k: v for k, v in values.items() if k in M.HGB_PARAMS}
    params["early_stopping"] = False
    return {"features": groups, "target": values.get("target", "resid"), "params": params}


def score_config(cache, config, seed=42, trial=None):
    """Mean validation MAE of one configuration (reported per window so Optuna can prune)."""
    maes = []
    for i, w in enumerate(cache.windows):
        model = M.GradientBoosting("gb_final", config["features"], config["target"], config["params"], seed)
        model.fit_panel(w["train"])
        pred = model.predict_rows(w["test"]).Pred.values
        maes.append(float(np.mean(np.abs(pred[w["observed"]] - w["y"][w["observed"]]))))
        if trial is not None:
            import optuna
            trial.report(float(np.mean(maes)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(maes)), maes


def tune_gradient_boosting(cache, space, n_trials=40, timeout_minutes=30, seed=42, callback=None):
    """Optuna study over the search space. Returns (best config, study)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner,
                                study_name="gb_final_validation_mae")

    def objective(trial):
        config = sample_config(trial, space)
        mean_mae, maes = score_config(cache, config, seed, trial)
        trial.set_user_attr("window_mae", [round(m, 3) for m in maes])
        return mean_mae

    callbacks = [callback] if callback else None
    study.optimize(objective, n_trials=n_trials, timeout=timeout_minutes * 60, callbacks=callbacks,
                   gc_after_trial=True)
    best = config_from_values(study.best_trial.params)
    return best, study


def trials_table(study):
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "duration", "user_attrs"))
    df.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in df.columns]
    df["duration_s"] = df.pop("duration").dt.total_seconds().round(1)
    return df.rename(columns={"value": "val_mae"}).sort_values("val_mae", na_position="last")


# ---------------------------------------------------------------- SARIMA
def _aic_for_station(series, grid, period):
    rows = []
    model = M.Sarima(period=period)
    for order in grid:
        try:
            res = M.fit_sarimax(model.spec(series, order))
            aic = float(res.aic) if np.isfinite(res.aic) else np.inf
        except Exception:
            aic = np.inf
        rows.append((order, aic))
    return rows


def select_sarima_orders(history, grid_cfg, period=7, n_jobs=-1):
    """Best (p, q, P, Q) per station by AIC on `history`. Returns (orders dict, AIC table)."""
    from joblib import Parallel, delayed

    grid = list(itertools.product(grid_cfg["p"], grid_cfg["q"], grid_cfg["P"], grid_cfg["Q"]))
    wide = history.pivot(index="Date", columns="StationId", values="AQI").asfreq("D")
    sids = list(wide.columns)
    results = Parallel(n_jobs=n_jobs)(delayed(_aic_for_station)(wide[s].dropna(), grid, period) for s in sids)
    table, orders = [], {}
    for sid, rows in zip(sids, results):
        best = min(rows, key=lambda r: r[1])
        orders[sid] = best[0]
        for order, aic in rows:
            table.append({"StationId": sid, "p": order[0], "q": order[1], "P": order[2], "Q": order[3],
                          "aic": aic, "selected": order == best[0]})
    return orders, pd.DataFrame(table)


# ---------------------------------------------------------------- ensemble and intervals
def tune_ensemble_weight(sarima_val, gb_val, step=0.05):
    """Weight w for w * SARIMA + (1 - w) * GB that minimises validation MAE on measured days."""
    keys = ["Fold", "StationId", "Date", "h", "Actual", "Observed"]
    m = sarima_val[keys + ["Pred"]].merge(gb_val[keys + ["Pred"]], on=keys, suffixes=("_s", "_g"))
    m = m[m.Observed]
    curve = []
    for w in np.round(np.arange(0, 1 + 1e-9, step), 4):
        pred = w * m.Pred_s + (1 - w) * m.Pred_g
        curve.append({"weight_sarima": w, "val_mae": float(np.mean(np.abs(pred - m.Actual)))})
    curve = pd.DataFrame(curve)
    best = float(curve.loc[curve.val_mae.idxmin(), "weight_sarima"])
    return best, curve


def conformal_margin(val_preds, alpha=0.2):
    """Split-conformal widening (CQR): the (1 - alpha) quantile of how far measured values fall
    outside the raw quantile interval on the validation windows."""
    d = val_preds[val_preds.Observed]
    scores = np.maximum(d.Low - d.Actual, d.Actual - d.High).values
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))
