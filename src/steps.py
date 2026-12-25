"""Entry points for the Azure ML pipeline steps (one sub-command per component).

    prepare   raw station files -> cleaned daily data with AQI
    model     one model (gb_v1, sarima or gb_final): tune on the validation windows, score the
              validation and test windows, fit on all data, forecast
    ensemble  weighted SARIMA + gradient boosting; weight tuned on the validation windows
    select    pick the candidate with the lowest VALIDATION MAE, evaluate everything on the test
              windows (with baselines), write the model card, register the selected model
    publish   copy the dashboard files to the run folder and the 'latest' folder

Settings come from config.yaml; a few can be overridden on the command line.
The same commands run on a laptop:

    python steps.py prepare  --raw ../data/raw --processed out/processed
    python steps.py model    --model gb_v1    --processed out/processed --output out/gb_v1
    python steps.py model    --model sarima   --processed out/processed --output out/sarima
    python steps.py model    --model gb_final --processed out/processed --output out/gb_final
    python steps.py ensemble --processed out/processed --sarima out/sarima --gb-final out/gb_final --output out/ensemble
    python steps.py select   --processed out/processed --gb-v1 out/gb_v1 --sarima out/sarima \\
                             --gb-final out/gb_final --ensemble out/ensemble --output out/selected
    python steps.py publish  --processed out/processed --selected out/selected --run-out out/run --latest-out out/latest
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluation as E  # noqa: E402
import models as M  # noqa: E402
import pipeline  # noqa: E402
import tuning as T  # noqa: E402
from config import load_config  # noqa: E402

DAILY = "tn_aqi_daily.csv"
VAL = "val_predictions.csv"
TEST = "test_predictions.csv"
BACKTEST = "backtest_predictions.csv"   # test-window predictions of every model (for the dashboard)
COMPARISON = "model_comparison.csv"
FORECAST = "forecast.csv"
MODEL_FILE = "model.joblib"
INFO = "model_info.json"
BEST = "best_model.json"
CARD = "model_card.md"
EVAL = "evaluation.json"
RUN_INFO = "run_info.json"
EXTRA = ["horizon_metrics.csv", "station_metrics.csv", "event_metrics.csv"]
DASHBOARD_FILES = [BACKTEST, COMPARISON, FORECAST, EVAL, CARD] + EXTRA

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- helpers
def _mlflow():
    """mlflow when running inside Azure ML (or when a tracking URI is set), else None."""
    if not (os.environ.get("MLFLOW_TRACKING_URI") or os.environ.get("AZUREML_RUN_ID")):
        return None
    try:
        import mlflow
        return mlflow
    except ImportError:
        return None


def _slug(name):
    return re.sub(r"_+", "_", "".join(c if c.isalnum() else "_" for c in name.lower())).strip("_")


def _log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _daily(folder):
    return pd.read_csv(Path(folder) / DAILY, parse_dates=["Date"])


def _read(folder, name):
    return pd.read_csv(Path(folder) / name, parse_dates=["Date", "Origin"])


def _cfg(a):
    return load_config(getattr(a, "config", None), **{
        "split.horizon": getattr(a, "horizon", None),
        "split.n_val_folds": getattr(a, "n_val_folds", None),
        "split.n_test_folds": getattr(a, "n_test_folds", None),
        "models.gb_final.n_trials": getattr(a, "n_trials", None),
    })


def _mae(res, observed_only=True):
    d = M.scored(res, observed_only)
    return float(np.mean(np.abs(d.Pred - d.Actual)))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def _save_model_output(out, key, cfg, splits, val, test, fitted, fc, params, seconds, extra=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = M.DISPLAY[key]
    val.assign(Model=name).to_csv(out / VAL, index=False)
    test.assign(Model=name).to_csv(out / TEST, index=False)
    fc.to_csv(out / FORECAST, index=False)
    joblib.dump(fitted, out / MODEL_FILE)
    obs = cfg["scoring"]["observed_only"]
    val_w = [_mae(g, obs) for _, g in val.groupby("Fold")]
    info = {"key": key, "model": name, "horizon": cfg["split"]["horizon"],
            "val_origins": [str(o.date()) for o in splits["val"]],
            "test_origins": [str(o.date()) for o in splits["test"]],
            "val_mae": round(_mae(val, obs), 4), "val_mae_by_window": [round(v, 3) for v in val_w],
            "test_mae": round(_mae(test, obs), 4), "params": params, "seconds": round(seconds, 1)}
    info.update(extra or {})
    (out / INFO).write_text(json.dumps(info, indent=2, default=_json_default))
    _log(f"{name}: validation MAE {info['val_mae']:.2f} | test MAE {info['test_mae']:.2f} | {seconds:.0f} s")

    mlf = _mlflow()
    if mlf:
        mlf.log_param("model", name)
        flat = {f"p_{k}": v for k, v in (params.get("params", {}) if isinstance(params, dict) else {}).items()}
        flat.update({k: v for k, v in (params or {}).items() if not isinstance(v, (dict, list))})
        if flat:
            mlf.log_params({k: str(v)[:250] for k, v in flat.items()})
        mlf.log_metrics({"val_mae": info["val_mae"], "test_mae": info["test_mae"]})
        for i, v in enumerate(val_w):
            mlf.log_metric("val_window_mae", v, step=i + 1)
        mlf.log_artifact(str(out / INFO))
    return info


def _histories(df, splits):
    t = time.time()
    h = {o: M.causal_history(df, o) for o in splits["val"] + splits["test"]}
    _log(f"Leakage-free histories for {len(h)} windows built in {time.time() - t:.0f} s")
    return h


# ---------------------------------------------------------------- steps
def step_prepare(a):
    out = Path(a.processed)
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    for f in sorted(Path(a.raw).glob("*.csv")):
        d = pd.read_csv(f)
        d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
        problems += pipeline.validate_file(d, f.name)
    if problems:
        raise ValueError("Input files failed validation:\n" + "\n".join(problems))
    df = pipeline.prepare(a.raw)
    df.to_csv(out / DAILY, index=False)
    _log(f"Prepared {len(df):,} rows for {df.StationId.nunique()} stations; "
         f"{(df.n_imputed > 0).mean():.1%} of days have at least one imputed reading")
    mlf = _mlflow()
    if mlf:
        mlf.log_metrics({"stations": df.StationId.nunique(), "rows": len(df),
                         "share_rows_imputed": float((df.n_imputed > 0).mean()), "mean_aqi": float(df.AQI.mean())})


def step_model(a):
    t0 = time.time()
    cfg = _cfg(a)
    seed, H = cfg["seed"], cfg["split"]["horizon"]
    df = _daily(a.processed)
    splits = M.make_splits(df, H, cfg["split"]["n_val_folds"], cfg["split"]["n_test_folds"],
                           cfg["split"]["min_train_days"], cfg["split"].get("val_layout", "spread"))
    _log(f"Validation origins {[str(o.date()) for o in splits['val']]}, test origins "
         f"{[str(o.date()) for o in splits['test']]}")
    hist = _histories(df, splits)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    extra = {}
    log = lambda f, m: _log(m)  # noqa: E731

    if a.model == "gb_v1":
        conf = cfg["models"]["gb_v1"]
        def make():
            return M.gb_from_config("gb_v1", conf, seed)
        val = M.run_windows(df, splits["val"], make, H, hist, progress=log, label="validation")
        test = M.run_windows(df, splits["test"], make, H, hist, progress=log, label="test")
        final = make().fit(df, H)
        fc = M.forecast_table(final, df, H)
        params = conf

    elif a.model == "gb_final":
        conf = cfg["models"]["gb_final"]
        cache = T.WindowCache(df, splits["val"], H, hist)
        mlf = _mlflow()

        def on_trial(study, trial):
            import optuna
            if trial.state == optuna.trial.TrialState.COMPLETE:
                _log(f"trial {trial.number:3d}: validation MAE {trial.value:.3f} (best {study.best_value:.3f})")
                if mlf:
                    mlf.log_metric("trial_val_mae", trial.value, step=trial.number)
                    mlf.log_metric("best_val_mae_so_far", study.best_value, step=trial.number)
            else:
                _log(f"trial {trial.number:3d}: {trial.state.name.lower()} after "
                     f"{len(trial.intermediate_values)} window(s)")

        _log(f"Optuna: {conf['n_trials']} trials, TPE sampler, median pruner")
        best, study = T.tune_gradient_boosting(cache, conf["search_space"], conf["n_trials"],
                                               conf["timeout_minutes"], seed, on_trial)
        trials = T.trials_table(study)
        trials.to_csv(out / "tuning_trials.csv", index=False)
        alpha = conf["interval_alpha"]
        best["alpha"] = alpha
        _log(f"Best configuration: {best}")

        def make(margin=0.0):
            m = M.gb_from_config("gb_final", best, seed)
            m.conformal = margin
            return m
        val = M.run_windows(df, splits["val"], make, H, hist, {"intervals": True}, log, "validation")
        margin = T.conformal_margin(val, alpha)
        val["Low"] = np.clip(val.Low - margin, 0, None)
        val["High"] = val.High + margin
        _log(f"Conformal interval adjustment: {margin:+.2f} AQI points")
        test = M.run_windows(df, splits["test"], lambda: make(margin), H, hist, {"intervals": True}, log, "test")
        final = make(margin).fit(df, H, intervals=True)
        fc = M.forecast_table(final, df, H)
        params = best
        n_done = int((trials.state == "COMPLETE").sum())
        extra = {"n_trials": len(trials), "n_completed": n_done, "conformal_margin": margin}
        if mlf:
            mlf.log_artifact(str(out / "tuning_trials.csv"))
            mlf.log_metric("conformal_margin", margin)
            mlf.log_metric("n_trials_completed", n_done)

    elif a.model == "sarima":
        conf = cfg["models"]["sarima"]
        tables = []
        def orders_for(h, stage):
            t = time.time()
            orders, tab = T.select_sarima_orders(h, conf["grid"], conf["seasonal_period"], conf["n_jobs"])
            tables.append(tab.assign(stage=stage))
            _log(f"SARIMA orders ({stage}) chosen by AIC in {time.time() - t:.0f} s")
            return orders
        o_val = orders_for(hist[splits["val"][0]], "validation")
        val = M.run_windows(df, splits["val"], lambda: M.Sarima(o_val, conf["seasonal_period"]), H, hist,
                            progress=log, label="validation")
        o_test = orders_for(hist[splits["test"][0]], "test")
        test = M.run_windows(df, splits["test"], lambda: M.Sarima(o_test, conf["seasonal_period"]), H, hist,
                             progress=log, label="test")
        o_final = orders_for(df, "final")
        final = M.Sarima(o_final, conf["seasonal_period"]).fit(df, H)
        fc = M.forecast_table(final, df, H)
        pd.concat(tables).to_csv(out / "sarima_orders.csv", index=False)
        params = {"orders_final": {int(k): list(v) for k, v in o_final.items()}, "grid": conf["grid"]}
    else:
        raise ValueError(a.model)

    _save_model_output(out, a.model, cfg, splits, val, test, final, fc, params, time.time() - t0, extra)


def step_ensemble(a):
    t0 = time.time()
    cfg = load_config(a.config)
    df = _daily(a.processed)
    s_val, g_val = _read(a.sarima, VAL), _read(a.gb_final, VAL)
    s_test, g_test = _read(a.sarima, TEST), _read(a.gb_final, TEST)
    w, curve = T.tune_ensemble_weight(s_val, g_val, cfg["models"]["ensemble"]["weight_grid_step"])
    _log(f"Ensemble weight on SARIMA tuned on validation: {w:.2f}")

    def combine(s, g):
        keys = ["Fold", "Origin", "StationId", "Date", "h", "Actual", "Observed"]
        m = s[keys + ["Pred"]].merge(g[keys + ["Pred"]], on=keys, suffixes=("_s", "_g"))
        return m[keys].assign(Pred=w * m.Pred_s + (1 - w) * m.Pred_g)

    info_g = json.loads((Path(a.gb_final) / INFO).read_text())
    cfg["split"]["horizon"] = info_g["horizon"]
    splits = {k: [pd.Timestamp(d) for d in info_g[f"{k}_origins"]] for k in ("val", "test")}
    fitted = M.Ensemble(joblib.load(Path(a.sarima) / MODEL_FILE), joblib.load(Path(a.gb_final) / MODEL_FILE), w)
    fc = M.forecast_table(fitted, df, info_g["horizon"])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "weight_curve.csv", index=False)
    _save_model_output(out, "ensemble", cfg, splits, combine(s_val, g_val), combine(s_test, g_test), fitted, fc,
                       {"weight_sarima": w}, time.time() - t0)


def step_select(a):
    cfg = load_config(a.config)
    df = _daily(a.processed)
    folders = {"gb_v1": a.gb_v1, "sarima": a.sarima, "gb_final": a.gb_final, "ensemble": a.ensemble}
    folders = {k: Path(v) for k, v in folders.items() if v}
    infos = {k: json.loads((f / INFO).read_text()) for k, f in folders.items()}
    ref = infos["gb_final"] if "gb_final" in infos else next(iter(infos.values()))
    H = ref["horizon"]
    cfg["split"]["horizon"] = H
    splits = {k: [pd.Timestamp(d) for d in ref[f"{k}_origins"]] for k in ("val", "test")}

    # selection uses validation scores only
    val_scores = {infos[k]["model"]: infos[k]["val_mae"] for k in infos}
    best_name = min(val_scores, key=val_scores.get)
    best_key = M.KEY_FROM_DISPLAY[best_name]
    _log("Validation MAE: " + ", ".join(f"{m} {v:.2f}" for m, v in sorted(val_scores.items(), key=lambda x: x[1])))
    _log(f"Selected on validation: {best_name}")

    # test windows: candidates plus reference baselines
    tests = [_read(f, TEST) for f in folders.values()]
    hist = {o: M.causal_history(df, o) for o in splits["test"]}
    for b in cfg["evaluation"]["baselines"]:
        tests.append(M.run_windows(df, splits["test"], M.BASELINES[b], H, hist).assign(Model=M.DISPLAY[b]))
    test_all = pd.concat(tests, ignore_index=True)
    names = df.drop_duplicates("StationId").set_index("StationId").Station
    test_all["Station"] = test_all.StationId.map(names)
    scored = M.scored(test_all, cfg["scoring"]["observed_only"])
    scale = E.mase_scale(df, splits["test"][0], cfg["scoring"]["mase_season"])
    band = scored[scored.Model == M.DISPLAY["gb_final"]] if "gb_final" in folders else None
    table, report = E.evaluate(scored, val_scores, scale, cfg, band, names)
    _log("Test results:\n" + table[["Role", "Validation MAE", "MAE", "MAE 95% CI low", "MAE 95% CI high",
                                    "RMSE", "MASE"]].round(2).to_string())

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    test_all.to_csv(out / BACKTEST, index=False)
    table.round(4).to_csv(out / COMPARISON)
    report["horizon"].to_csv(out / "horizon_metrics.csv", index=False)
    report["station"].to_csv(out / "station_metrics.csv", index=False)
    report["events"].to_csv(out / "event_metrics.csv", index=False)

    # forecast of the selected model, with the calibrated 80% band from gradient boosting
    fc = pd.read_csv(folders[best_key] / FORECAST, parse_dates=["Date"])
    if "gb_final" in folders and best_key != "gb_final":
        g = pd.read_csv(folders["gb_final"] / FORECAST, parse_dates=["Date"])
        g = g[["StationId", "Date", "AQI_low", "AQI_high"]]
        fc = fc.drop(columns=["AQI_low", "AQI_high"]).merge(g, on=["StationId", "Date"], how="left")
        fc["AQI_low"] = fc[["AQI_low", "AQI_forecast"]].min(axis=1)
        fc["AQI_high"] = fc[["AQI_high", "AQI_forecast"]].max(axis=1)
        fc = fc[["StationId", "Station", "Date", "h", "AQI_forecast", "AQI_low", "AQI_high", "Category", "Model"]]
    fc.to_csv(out / FORECAST, index=False)
    shutil.copy(folders[best_key] / MODEL_FILE, out / MODEL_FILE)

    data_info = {"stations": int(df.StationId.nunique()), "from": str(df.Date.min().date()),
                 "to": str(df.Date.max().date()), "rows": len(df), "imputed_share": float((df.n_imputed > 0).mean())}
    card = E.model_card(best_name, table, report, splits, infos[best_key]["params"], data_info, cfg)
    (out / CARD).write_text(card)
    row = table.loc[best_name]
    best = {"model": best_name, "key": best_key, "selected_on": "validation MAE",
            "val_mae": float(row["Validation MAE"]), "test_mae": float(row.MAE),
            "test_mae_ci": [float(row["MAE 95% CI low"]), float(row["MAE 95% CI high"])],
            "test_rmse": float(row.RMSE), "candidates": list(val_scores), "registered_as": None}
    evaluation = {"best": best, "best_baseline": report["best_baseline"], "intervals": report["intervals"],
                  "splits": {k: [str(o.date()) for o in v] for k, v in splits.items()}, "horizon": H,
                  "observed_only": cfg["scoring"]["observed_only"]}

    mlf = _mlflow()
    if mlf:
        for name, r in table.iterrows():
            mlf.log_metric(f"test_mae_{_slug(name)}", float(r.MAE))
            if r.Role == "candidate":
                mlf.log_metric(f"val_mae_{_slug(name)}", float(r["Validation MAE"]))
        mlf.log_param("selected_model", best_name)
        mlf.log_metrics({"selected_val_mae": best["val_mae"], "selected_test_mae": best["test_mae"]})
        if report["intervals"]:
            mlf.log_metric("interval_coverage", report["intervals"]["coverage"])
        for f in [COMPARISON, CARD] + EXTRA:
            mlf.log_artifact(str(out / f))
        if a.register_name:
            best["registered_as"] = register(out / MODEL_FILE, out / CARD, a.register_name, best, df)
    evaluation["best"] = best
    (out / EVAL).write_text(json.dumps(evaluation, indent=2, default=_json_default))
    (out / BEST).write_text(json.dumps(best, indent=2, default=_json_default))


def register(model_file, card_file, name, best, history):
    """Log the selected model as an MLflow pyfunc model (with its model card) and register it."""
    import mlflow.pyfunc
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    fitted = joblib.load(model_file)
    sample = history[["StationId", "Date", "AQI", "PM2.5", "PM10", "NO2", "CO"]].copy()
    sample["Date"] = sample["Date"].astype(str)
    example_out = fitted.predict(history, fitted.horizon).head(5)
    signature = infer_signature(sample.head(5), example_out, params={"horizon": int(fitted.horizon)})
    info = mlflow.pyfunc.log_model(
        artifact_path="aqi_forecaster",
        python_model=M.AqiForecaster(),
        artifacts={"model": str(model_file), "model_card": str(card_file)},
        code_paths=[str(HERE / f) for f in ("models.py", "pipeline.py", "aqi.py", "config.py", "config.yaml")],
        signature=signature,
        registered_model_name=name,
    )
    version = getattr(info, "registered_model_version", None)
    try:
        client = MlflowClient()
        if version is None:
            version = max(int(v.version) for v in client.search_model_versions(f"name='{name}'"))
        tags = {"model_type": best["model"], "selected_on": "validation MAE",
                "val_mae": f"{best['val_mae']:.2f}", "test_mae": f"{best['test_mae']:.2f}",
                "test_mae_95ci": f"{best['test_mae_ci'][0]:.2f}-{best['test_mae_ci'][1]:.2f}",
                "test_rmse": f"{best['test_rmse']:.2f}", "candidates": ", ".join(best["candidates"])}
        for k, v in tags.items():
            client.set_model_version_tag(name, str(version), k, v)
        client.update_model_version(name, str(version), description=Path(card_file).read_text()[:4000])
    except Exception as e:  # tags are a bonus
        _log(f"Could not tag the model version: {e}")
    _log(f"Registered {best['model']} as '{name}' version {version}")
    return {"name": name, "version": str(version)}


def step_publish(a):
    sel = Path(a.selected)
    daily = _daily(a.processed)
    best = json.loads((sel / BEST).read_text())
    fc = pd.read_csv(sel / FORECAST)
    info = {
        "job_name": os.environ.get("AZUREML_ROOT_RUN_ID") or os.environ.get("AZUREML_RUN_ID") or "local",
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "stations": int(daily.StationId.nunique()),
        "data_from": str(daily.Date.min().date()),
        "data_to": str(daily.Date.max().date()),
        "horizon": int(fc.h.max()),
        "forecast_model": best["model"],
        "val_mae": best["val_mae"],
        "test_mae": best["test_mae"],
        "registered_model": best.get("registered_as"),
        "source": a.source,
    }
    for target in [a.run_out, a.latest_out]:
        t = Path(target)
        t.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(a.processed) / DAILY, t / DAILY)
        for name in DASHBOARD_FILES:
            if (sel / name).exists():
                shutil.copy(sel / name, t / name)
        (t / RUN_INFO).write_text(json.dumps(info, indent=2, default=_json_default))
    _log(f"Published results: {info}")


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--raw", required=True)
    p.add_argument("--processed", required=True)

    p = sub.add_parser("model")
    p.add_argument("--model", required=True, choices=M.MODEL_KEYS)
    p.add_argument("--processed", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--n-val-folds", type=int, default=None)
    p.add_argument("--n-test-folds", type=int, default=None)
    p.add_argument("--n-trials", type=int, default=None)

    p = sub.add_parser("ensemble")
    p.add_argument("--processed", required=True)
    p.add_argument("--sarima", required=True)
    p.add_argument("--gb-final", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default=None)

    p = sub.add_parser("select")
    p.add_argument("--processed", required=True)
    p.add_argument("--gb-v1", default=None)
    p.add_argument("--sarima", default=None)
    p.add_argument("--gb-final", default=None)
    p.add_argument("--ensemble", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--register-name", default=load_config()["registry"]["model_name"])

    p = sub.add_parser("publish")
    p.add_argument("--processed", required=True)
    p.add_argument("--selected", required=True)
    p.add_argument("--run-out", required=True)
    p.add_argument("--latest-out", required=True)
    p.add_argument("--source", default="bundled")

    a = ap.parse_args(argv)
    {"prepare": step_prepare, "model": step_model, "ensemble": step_ensemble,
     "select": step_select, "publish": step_publish}[a.step](a)


if __name__ == "__main__":
    main()
