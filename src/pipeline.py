"""Data preparation, feature building and the local end-to-end run.

Command line (from the project root):
    python src/pipeline.py                         # settings from src/config.yaml
    python src/pipeline.py --trials 10 --no-sarima # quicker run
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aqi  # noqa: E402

REQUIRED_COLUMNS = {"StationId", "Date", "PM2.5", "PM10", "NO2", "CO", "O3"}

# Bhogi and Deepavali dates used as an event feature
FESTIVALS = pd.to_datetime([
    "2023-01-14", "2023-11-12", "2024-01-14", "2024-10-31",
    "2025-01-13", "2025-10-20",
])

def _noop(frac, msg):
    pass


# ---------------------------------------------------------------- data checks
def validate_file(df, name="file"):
    """Return a list of problems with an uploaded station file (empty list = OK)."""
    problems = []
    cols = set(df.columns)
    missing = REQUIRED_COLUMNS - cols
    if missing:
        problems.append(f"{name}: missing columns {sorted(missing)}")
        return problems
    dates = pd.to_datetime(df["Date"], errors="coerce")
    if dates.isna().any():
        problems.append(f"{name}: {int(dates.isna().sum())} dates could not be read")
    if df["StationId"].nunique() != 1:
        problems.append(f"{name}: expected one StationId per file, found {df['StationId'].nunique()}")
    if len(df) < 120:
        problems.append(f"{name}: only {len(df)} rows, at least 120 days are needed")
    if dates.duplicated().any():
        problems.append(f"{name}: duplicate dates found")
    return problems


# ---------------------------------------------------------------- step 1
def prepare(raw_dir, max_gap=7):
    """Load, clean and add AQI columns (notebook 01)."""
    raw = aqi.load_raw(raw_dir)
    # make sure every station has a row for every day in its range
    full = []
    for sid, g in raw.groupby("StationId"):
        idx = pd.date_range(g.Date.min(), g.Date.max(), freq="D")
        g = g.set_index("Date").reindex(idx).rename_axis("Date").reset_index()
        g["StationId"] = sid
        g[["Station", "Region"]] = g[["Station", "Region"]].ffill().bfill()
        g["StateCode"] = g.get("StateCode", pd.Series(dtype=object)).ffill().bfill()
        g["ID_Date"] = g["StateCode"].astype(str) + "_" + str(sid) + "_" + g.Date.dt.strftime("%Y-%m-%d")
        full.append(g)
    raw = pd.concat(full, ignore_index=True)
    df = aqi.compute_aqi(aqi.clean(raw, max_gap=max_gap))
    keep = (["ID_Date", "StateCode", "StationId", "Station", "Region", "Date"] + aqi.POLLUTANTS
            + [f"SI_{p}" for p in aqi.POLLUTANTS] + ["AQI", "Dominant", "Category"]
            + [f"imp_{p}" for p in aqi.POLLUTANTS] + ["n_imputed"])
    return df[keep].sort_values(["StationId", "Date"]).reset_index(drop=True)


# ---------------------------------------------------------------- features
def build_panel(df, horizon):
    """(origin, horizon) rows for every station; targets past the data get y = NaN."""
    parts = []
    for sid, g in df.groupby("StationId"):
        s = g.set_index("Date")
        y = np.log1p(s.AQI)
        f = pd.DataFrame(index=s.index)
        for k in range(7):
            f[f"lag{k}"] = y.shift(k)
        f["mean7"] = y.rolling(7).mean()
        f["mean28"] = y.rolling(28).mean()
        f["std7"] = y.rolling(7).std()
        for p in ["PM2.5", "PM10", "NO2", "CO"]:
            f[f"{p}_m7"] = np.log1p(s[p]).rolling(7).mean()
        ly = y.rolling(7, center=True, min_periods=4).mean()
        for h in range(1, horizon + 1):
            p = f.copy()
            p["h"] = h
            p["StationId"] = sid
            p["Origin"] = p.index
            p["Target"] = p.index + pd.Timedelta(days=h)
            p["y"] = y.reindex(p["Target"]).values
            p["last_year"] = ly.reindex(p["Target"] - pd.Timedelta(days=364)).values
            parts.append(p)
    panel = pd.concat(parts, ignore_index=True)
    t = panel["Target"]
    panel["doy_sin"] = np.sin(2 * np.pi * t.dt.dayofyear / 365.25)
    panel["doy_cos"] = np.cos(2 * np.pi * t.dt.dayofyear / 365.25)
    panel["month"] = t.dt.month
    panel["dow"] = t.dt.dayofweek
    panel["festival"] = t.isin(FESTIVALS).astype(int)
    panel["after_festival"] = (t - pd.Timedelta(days=1)).isin(FESTIVALS).astype(int)
    return panel.dropna(subset=["mean28"])


# ---------------------------------------------------------------- everything (local)
def run_all(raw_dir, out_dir, horizon=None, n_folds=None, use_sarima=True, n_trials=None, progress=_noop):
    """Run the whole pipeline on this machine and write the files the dashboard reads.

    Calls the same step functions as the Azure ML components (src/steps.py), in the same order:
    prepare, one step per model (tuning + validation + test + final fit), ensemble,
    evaluate/select, publish. n_folds sets the number of test windows (validation follows config.yaml).
    """
    import shutil
    import tempfile

    import steps

    t0 = time.time()
    out_dir = Path(out_dir)
    work = Path(tempfile.mkdtemp(prefix="aqi_run_"))
    common = []
    if horizon:
        common += ["--horizon", str(horizon)]
    if n_folds:
        common += ["--n-test-folds", str(n_folds)]
    try:
        progress(0.02, "Cleaning data and calculating AQI")
        steps.main(["prepare", "--raw", str(raw_dir), "--processed", str(work / "processed")])
        plan = [("gb_v1", 0.10, 0.25), ("gb_final", 0.25, 0.60)] + ([("sarima", 0.60, 0.88)] if use_sarima else [])
        for key, lo, _hi in plan:
            extra = ["--n-trials", str(n_trials)] if (key == "gb_final" and n_trials) else []
            progress(lo, f"{key}: tuning, validation and test windows, final fit")
            steps.main(["model", "--model", key, "--processed", str(work / "processed"),
                        "--output", str(work / key)] + common + extra)
        if use_sarima:
            progress(0.88, "Ensemble: tuning the weight on validation")
            steps.main(["ensemble", "--processed", str(work / "processed"), "--sarima", str(work / "sarima"),
                        "--gb-final", str(work / "gb_final"), "--output", str(work / "ensemble")])
        progress(0.92, "Evaluating on the test windows and selecting the best model")
        sel = ["select", "--processed", str(work / "processed"), "--gb-v1", str(work / "gb_v1"),
               "--gb-final", str(work / "gb_final"), "--output", str(work / "selected"), "--register-name", ""]
        if use_sarima:
            sel += ["--sarima", str(work / "sarima"), "--ensemble", str(work / "ensemble")]
        steps.main(sel)
        steps.main(["publish", "--processed", str(work / "processed"), "--selected", str(work / "selected"),
                    "--run-out", str(work / "run"), "--latest-out", str(out_dir), "--source", "local"])
        best = json.loads((work / "selected" / "best_model.json").read_text())
    finally:
        shutil.rmtree(work, ignore_errors=True)

    progress(1.0, f"Finished in {time.time() - t0:.0f} s")
    return {"data": pd.read_csv(out_dir / "tn_aqi_daily.csv", parse_dates=["Date"]),
            "backtest": pd.read_csv(out_dir / "backtest_predictions.csv", parse_dates=["Date"]),
            "comparison": pd.read_csv(out_dir / "model_comparison.csv", index_col=0),
            "forecast": pd.read_csv(out_dir / "forecast.csv", parse_dates=["Date"]),
            "best_model": best["model"], "seconds": time.time() - t0}


if __name__ == "__main__":
    root = aqi.find_root(Path(__file__).parent)
    ap = argparse.ArgumentParser(description="Run the AQI pipeline end to end on this machine.")
    ap.add_argument("--raw", default=str(root / "data" / "raw"), help="folder with station CSV files")
    ap.add_argument("--out", default=str(root / "data" / "processed"), help="output folder")
    ap.add_argument("--horizon", type=int, default=None, help="forecast horizon in days (default: config)")
    ap.add_argument("--folds", type=int, default=None, help="test windows (default: config)")
    ap.add_argument("--trials", type=int, default=None, help="Optuna trials for gradient boosting (default: config)")
    ap.add_argument("--no-sarima", action="store_true", help="skip SARIMA and the ensemble (faster)")
    a = ap.parse_args()

    out = run_all(a.raw, a.out, a.horizon, a.folds, not a.no_sarima, a.trials,
                  progress=lambda f, m: print(f"[{f * 100:5.1f}%] {m}", flush=True))
    print()
    print(out["comparison"].round(2).to_string())
    print(f"\nBest model (chosen on validation): {out['best_model']}. Files written to {a.out}")
