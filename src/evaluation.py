"""Evaluation on the test windows.

Point accuracy   MAE, RMSE, MASE (scaled by a 7-day seasonal naive forecast), bias,
                 AQI category accuracy and within-one-category accuracy
Uncertainty      95% confidence interval for MAE by moving-block bootstrap over days
Significance     Diebold-Mariano test (Harvey small-sample correction, HAC variance)
Breakdowns       error by horizon and by station
Events           precision / recall / F1 for days above AQI 100 and 200
Intervals        coverage, mean width and Winkler interval score of the 80% interval
"""

import math

import numpy as np
import pandas as pd

import aqi


# ---------------------------------------------------------------- point metrics
def mase_scale(df, before, season=7):
    """Per-station in-sample MAE of a seasonal naive forecast, using data before `before`."""
    wide = df[df.Date < before].pivot(index="Date", columns="StationId", values="AQI").asfreq("D")
    return (wide - wide.shift(season)).abs().mean()


def point_metrics(res, scale=None):
    a, p = res.Actual.values, res.Pred.values
    err = p - a
    cat_a = aqi.aqi_category(a).map({c: i for i, c in enumerate(aqi.CATEGORY_ORDER)}).values
    cat_p = aqi.aqi_category(p).map({c: i for i, c in enumerate(aqi.CATEGORY_ORDER)}).values
    out = {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Bias": float(np.mean(err)),
        "Category acc": float(np.mean(cat_a == cat_p) * 100),
        "Within 1 category": float(np.mean(np.abs(cat_a - cat_p) <= 1) * 100),
        "n": int(len(res)),
    }
    if scale is not None:
        s = res.StationId.map(scale).values
        out["MASE"] = float(np.mean(np.abs(err) / s))
    return out


def mae_ci(res, reps=1000, block=7, confidence=0.95, seed=42):
    """Moving-block bootstrap over dates: keeps the correlation between nearby days."""
    g = res.assign(ae=(res.Pred - res.Actual).abs()).groupby("Date").ae.agg(["sum", "count"]).sort_index()
    sums, counts = g["sum"].values, g["count"].values
    n = len(g)
    if n < block * 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    stats = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(stats, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    return float(lo), float(hi)


def diebold_mariano(res_a, res_b, h_max=28):
    """DM test on daily mean absolute errors of two models over the same days.
    Negative statistic = model A more accurate. Returns (statistic, two-sided p-value)."""
    from scipy import stats

    keys = ["StationId", "Date"]
    m = res_a[keys + ["Actual", "Pred"]].merge(res_b[keys + ["Pred"]], on=keys, suffixes=("_a", "_b"))
    d = (m.Pred_a - m.Actual).abs() - (m.Pred_b - m.Actual).abs()
    d = d.groupby(m.Date).mean().sort_index().values
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    lag = min(h_max - 1, n // 4)
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / math.sqrt(var / n)
    hln = math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)   # Harvey-Leybourne-Newbold
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


# ---------------------------------------------------------------- breakdowns
def by_horizon(res):
    return (res.assign(ae=(res.Pred - res.Actual).abs(), se=(res.Pred - res.Actual) ** 2)
            .groupby(["Model", "h"]).agg(MAE=("ae", "mean"), RMSE=("se", lambda s: float(np.sqrt(s.mean()))),
                                         n=("ae", "size")).reset_index())


def by_station(res, names=None):
    t = (res.assign(ae=(res.Pred - res.Actual).abs(), err=res.Pred - res.Actual)
         .groupby(["Model", "StationId"]).agg(MAE=("ae", "mean"), Bias=("err", "mean"),
                                               Mean_AQI=("Actual", "mean"), n=("ae", "size")).reset_index())
    if names is not None:
        t.insert(2, "Station", t.StationId.map(names))
    return t


def event_metrics(res, thresholds=(100, 200)):
    rows = []
    for model, g in res.groupby("Model"):
        for t in thresholds:
            actual, pred = g.Actual.values > t, g.Pred.values > t
            tp = int(np.sum(actual & pred))
            fp = int(np.sum(~actual & pred))
            fn = int(np.sum(actual & ~pred))
            precision = tp / (tp + fp) if tp + fp else np.nan
            recall = tp / (tp + fn) if tp + fn else np.nan
            f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
            rows.append({"Model": model, "Threshold": t, "Actual days": int(actual.sum()),
                         "Predicted days": int(pred.sum()), "Precision": precision, "Recall": recall, "F1": f1})
    return pd.DataFrame(rows)


def interval_metrics(res, alpha=0.2):
    d = res.dropna(subset=["Low", "High"])
    a, lo, hi = d.Actual.values, d.Low.values, d.High.values
    width = hi - lo
    winkler = width + (2 / alpha) * ((lo - a) * (a < lo) + (a - hi) * (a > hi))
    return {"nominal": 1 - alpha, "coverage": float(np.mean((a >= lo) & (a <= hi))),
            "mean_width": float(np.mean(width)), "winkler": float(np.mean(winkler)), "n": int(len(d))}


# ---------------------------------------------------------------- full report
def evaluate(test_res, val_scores, scale, cfg, intervals=None, names=None):
    """Comparison table and report for all models on the test windows.

    test_res    test predictions of candidates and baselines (scored rows only)
    val_scores  {model name: validation MAE} for the candidates (selection is on validation)
    """
    ev = cfg["evaluation"]
    rows = {}
    for model, g in test_res.groupby("Model"):
        m = point_metrics(g, scale)
        m["MAE 95% CI low"], m["MAE 95% CI high"] = mae_ci(g, ev["bootstrap_reps"], ev["bootstrap_block_days"],
                                                           ev["confidence"], cfg["seed"])
        m["Validation MAE"] = val_scores.get(model, np.nan)
        m["Role"] = "candidate" if model in val_scores else "baseline"
        rows[model] = m
    table = pd.DataFrame(rows).T
    num = [c for c in table.columns if c != "Role"]
    table[num] = table[num].astype(float)
    best_baseline = table[table.Role == "baseline"].MAE.idxmin() if (table.Role == "baseline").any() else None
    if best_baseline:
        table["Skill vs best baseline (%)"] = (1 - table.MAE / table.loc[best_baseline, "MAE"]) * 100
        dm = {}
        base = test_res[test_res.Model == best_baseline]
        for model in table.index:
            if model == best_baseline:
                dm[model] = (np.nan, np.nan)
            else:
                dm[model] = diebold_mariano(test_res[test_res.Model == model], base,
                                            cfg["split"]["horizon"])
        table["DM stat vs best baseline"] = [dm[m][0] for m in table.index]
        table["DM p-value"] = [dm[m][1] for m in table.index]
    order = ["Role", "Validation MAE", "MAE", "MAE 95% CI low", "MAE 95% CI high", "RMSE", "MASE", "Bias",
             "Category acc", "Within 1 category", "Skill vs best baseline (%)", "DM stat vs best baseline",
             "DM p-value", "n"]
    table = table[[c for c in order if c in table.columns]]
    # candidates by validation MAE; ties keep the order of val_scores (simpler models first)
    cand = table[table.Role == "candidate"].reindex([m for m in val_scores if m in table.index])
    cand = cand.sort_values("Validation MAE", kind="stable")
    table = pd.concat([cand, table[table.Role == "baseline"].sort_values("MAE")])
    report = {
        "best_baseline": best_baseline,
        "horizon": by_horizon(test_res),
        "station": by_station(test_res, names),
        "events": event_metrics(test_res, ev["thresholds"]),
        "intervals": interval_metrics(intervals, cfg["models"]["gb_final"]["interval_alpha"])
        if intervals is not None and "Low" in intervals else None,
    }
    return table, report


def model_card(best, table, report, splits, params, data_info, cfg):
    """Markdown model card for the registered model."""
    r = table.loc[best]
    lines = [
        f"# Model card: {cfg['registry']['model_name']}",
        "",
        "## Overview",
        f"- **Selected model:** {best} (lowest validation MAE among the candidates)",
        "- **Task:** forecast daily CPCB AQI for each monitoring station, "
        f"{cfg['split']['horizon']} days ahead from the last observed day",
        "- **Input:** daily history with StationId, Date, AQI, PM2.5, PM10, NO2, CO "
        "(at least 60 days; about a year if last-year features are used)",
        "- **Output:** one forecast per station and day (StationId, Date, h, Pred)",
        "",
        "## Data",
        f"- {data_info['stations']} stations, {data_info['from']} to {data_info['to']}, "
        f"{data_info['rows']:,} station-days; {data_info['imputed_share']:.0%} of days have at least one "
        "imputed reading",
        "- Gaps are refilled before every window using only data up to that window (no look-ahead)",
        "- Scores count only days whose readings were all measured",
        "",
        "## Evaluation design",
        f"- Validation windows (tuning and model choice): {', '.join(str(o.date()) for o in splits['val'])} "
        f"+ {cfg['split']['horizon']} days each",
        f"- Test windows (scored once): {', '.join(str(o.date()) for o in splits['test'])} "
        f"+ {cfg['split']['horizon']} days each",
        "- Expanding window: each window is forecast by a model fitted only on data before it",
        "",
        "## Test results",
        f"- MAE {r['MAE']:.2f} AQI points (95% CI {r['MAE 95% CI low']:.2f} to {r['MAE 95% CI high']:.2f}), "
        f"RMSE {r['RMSE']:.2f}, MASE {r.get('MASE', float('nan')):.2f}, bias {r['Bias']:+.2f}",
        f"- AQI category accuracy {r['Category acc']:.1f}% (within one category: {r['Within 1 category']:.1f}%)",
    ]
    if "Skill vs best baseline (%)" in table:
        lines.append(f"- Skill vs best baseline ({report['best_baseline']}): {r['Skill vs best baseline (%)']:.1f}% "
                     f"lower MAE (Diebold-Mariano p = {r['DM p-value']:.3f})")
    ev = report["events"]
    for t in cfg["evaluation"]["thresholds"]:
        e = ev[(ev.Model == best) & (ev.Threshold == t)]
        if len(e):
            e = e.iloc[0]
            lines.append(f"- Days above AQI {t}: precision {e.Precision:.2f}, recall {e.Recall:.2f} "
                         f"({int(e['Actual days'])} such days in the test windows)")
    if report.get("intervals"):
        iv = report["intervals"]
        lines.append(f"- 80% interval (gradient boosting quantiles, conformally calibrated): "
                     f"coverage {iv['coverage']:.1%}, mean width {iv['mean_width']:.1f} AQI points")
    lines += ["", "## All candidates and baselines (test windows)", "",
              "| Model | Role | Validation MAE | Test MAE | 95% CI | RMSE | MASE |", "|---|---|---|---|---|---|---|"]
    for name, row in table.iterrows():
        lines.append(f"| {name} | {row.Role} | {row['Validation MAE']:.2f} | {row.MAE:.2f} | "
                     f"{row['MAE 95% CI low']:.2f} to {row['MAE 95% CI high']:.2f} | {row.RMSE:.2f} | "
                     f"{row.get('MASE', float('nan')):.2f} |")
    lines += ["", "## Settings", "", "```", str(params), "```", "",
              "## Limitations",
              "- Two years of data: seasonal patterns are learned from a single repeat",
              "- No weather inputs, which drive much of the day-to-day variation",
              "- CO and O3 use daily means rather than the 8-hour maxima in the CPCB method",
              "- Festival spikes (Bhogi, Deepavali) are under-predicted even with the festival feature",
              "- Stations with many gaps (Crescent Chengalpattu, Vellore) have fewer measured test days"]
    import re
    return re.sub(r"\bnan\b", "n/a", "\n".join(lines))
