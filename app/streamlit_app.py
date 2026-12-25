"""Tamil Nadu AQI dashboard.

Run from the project root:
    streamlit run app/streamlit_app.py

Results are read from data/processed/ (local mode) or from Azure Blob Storage
(AQI_RESULTS_SOURCE=azure, used on App Service). The Run pipeline tab either runs
the pipeline in this process (local) or submits an Azure ML pipeline job (azure).
"""

import hmac
import os
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# settings from a local .env file (App Service passes them as real environment variables instead)
if (ROOT / ".env").exists():
    for _line in (ROOT / ".env").read_text().splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"'))

import aqi  # noqa: E402
import pipeline  # noqa: E402
import storage  # noqa: E402

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REGION_DOMAIN = ["Chennai", "Rest of TN", "Other"]
# one fixed colour per model, so a model keeps its colour in every chart
MODEL_COLORS = dict(zip(["Gradient boosting (final)", "SARIMA", "Gradient boosting (v1)", "Ensemble (SARIMA + GB final)",
                         "Baseline: persistence", "Baseline: seasonal naive (7)", "Baseline: same week last year"],
                        aqi.SERIES))
CAT_COLORS = {name: col for _, name, col in aqi.CATEGORIES}
BANDS = pd.DataFrame(
    [(lo, hi, name) for (lo, (hi, name, _)) in zip([0, 50, 100, 200, 300, 400], aqi.CATEGORIES)],
    columns=["lo", "hi", "Category"],
)
MODE = os.environ.get("AQI_RESULTS_SOURCE", "local").lower()
GITHUB_URL = os.environ.get("AQI_GITHUB_URL", "https://github.com/yogeshs3518/tn-aqi-forecasting")

st.set_page_config(page_title="Tamil Nadu AQI", layout="wide")


@st.cache_resource
def get_store():
    return storage.get_store()


@st.cache_data(ttl=300, show_spinner="Loading results")
def load():
    store = get_store()
    daily = store.read_csv("tn_aqi_daily.csv", parse_dates=["Date"])
    if daily is None:
        return None, None, None, None, None
    return (daily,
            store.read_csv("forecast.csv", parse_dates=["Date"]),
            store.read_csv("backtest_predictions.csv", parse_dates=["Date"]),
            store.read_csv("model_comparison.csv", index_col=0),
            store.read_json("run_info.json"))


@st.cache_data(ttl=300, show_spinner=False)
def load_evaluation():
    store = get_store()
    card = store.read_bytes("model_card.md").decode() if store.exists("model_card.md") else None
    return (store.read_json("evaluation.json"), store.read_csv("horizon_metrics.csv"),
            store.read_csv("event_metrics.csv"), card)


def pipeline_inputs(key):
    """Shared input controls. Returns a dict, or None while the inputs are not valid."""
    source = st.radio("Input data", ["Bundled Tamil Nadu station files", "Upload my own station files"],
                      horizontal=True, key=f"{key}_source")
    uploads, mode = [], "Together"
    if source.startswith("Upload"):
        st.caption("One CSV per station with the columns StationId, Date, PM2.5, PM10, NO2, CO, O3 "
                   "(daily means; CO in mg/m3, the rest in ug/m3). Leave a column empty if that pollutant "
                   "is not measured. At least 120 days per station.")
        uploads = st.file_uploader("Station CSV files", type="csv", accept_multiple_files=True, key=f"{key}_files")
        mode = st.radio("Use the uploaded files", ["Together with the bundled stations", "On their own"],
                        horizontal=True, key=f"{key}_mode")

    c1, c2, c3 = st.columns(3)
    horizon = c1.select_slider("Forecast horizon (days)", options=[7, 14, 21, 28], value=28, key=f"{key}_h")
    folds = c2.slider("Test windows", 2, 6, 4,
                      help="Windows at the end of the data used only for the final scores. Tuning and model "
                           "choice use separate validation windows spread over the year before them.",
                      key=f"{key}_folds")
    use_sarima, n_trials = True, None
    if key == "local":
        use_sarima = c3.checkbox("Include SARIMA and the ensemble", value=True,
                                 help="Slower; untick for a faster run", key=f"{key}_sarima")
        n_trials = st.slider("Optuna trials for gradient boosting", 5, 60, 15,
                             help="The Azure pipeline uses the number in config.yaml (40)", key=f"{key}_trials")

    problems, frames = [], {}
    for f in uploads or []:
        try:
            d = pd.read_csv(f)
        except Exception as e:  # unreadable file
            problems.append(f"{f.name}: could not be read ({e})")
            continue
        d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
        problems += pipeline.validate_file(d, f.name)
        frames[Path(f.name).name] = d
    if problems:
        st.error("Fix these problems before running:\n\n- " + "\n- ".join(problems))
    ok = not problems and not (source.startswith("Upload") and not frames)
    return {"ok": ok, "frames": frames, "with_bundled": not frames or mode.startswith("Together"),
            "horizon": horizon, "folds": folds, "use_sarima": use_sarima, "n_trials": n_trials}


def local_run_ui():
    """Runs the whole pipeline inside this app (local mode)."""
    st.write("Runs every step of the project: cleaning and AQI calculation, tuning each model on the "
             "validation windows, scoring on the test windows, selecting the best model and forecasting. "
             "The results replace the files in `data/processed/` and every tab updates when the run finishes. "
             "A full run takes several minutes.")
    inp = pipeline_inputs("local")
    if not st.button("Run pipeline", type="primary", disabled=not inp["ok"]):
        return

    work = Path(tempfile.mkdtemp(prefix="aqi_raw_"))
    try:
        if inp["with_bundled"]:
            for f in RAW.glob("*.csv"):
                shutil.copy(f, work / f.name)
        for name, d in inp["frames"].items():
            d.to_csv(work / name, index=False)

        bar = st.progress(0.0, "Starting")
        with st.status("Running the pipeline", expanded=True) as status:
            log = st.empty()
            lines = []
            def progress(frac, msg):
                bar.progress(min(max(frac, 0.0), 1.0), msg)
                if not lines or lines[-1] != msg:
                    lines.append(msg)
                    log.markdown("\n".join(f"- {m}" for m in lines))
            try:
                out = pipeline.run_all(work, PROCESSED, inp["horizon"], inp["folds"], inp["use_sarima"],
                                       inp["n_trials"], progress)
            except Exception as e:
                status.update(label="Pipeline failed", state="error")
                st.exception(e)
                return
            status.update(label=f"Finished in {out['seconds']:.0f} s", state="complete")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    st.cache_data.clear()
    st.success(f"Done. {out['data'].Station.nunique()} stations, forecast made with **{out['best_model']}**. "
               "Press the button below to reload the dashboard with the new results.")
    st.dataframe(out["comparison"].round(2), width="stretch")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download forecast", out["forecast"].to_csv(index=False), "forecast.csv", "text/csv")
    d2.download_button("Download daily AQI", out["data"].to_csv(index=False), "tn_aqi_daily.csv", "text/csv")
    d3.download_button("Download model comparison", out["comparison"].round(3).to_csv(), "model_comparison.csv", "text/csv")
    st.button("Reload dashboard")


def azure_run_ui():
    """Submits the pipeline to Azure ML (azure mode). Protected by ADMIN_PASSWORD."""
    import azure_jobs as aj

    st.write("This dashboard is produced by an **Azure ML pipeline**. After the data is cleaned, each "
             "forecasting model runs as its own step: gradient boosting v1 (untuned reference), SARIMA "
             "(order chosen per station by AIC) and gradient boosting final (tuned with Optuna). An ensemble "
             "step tunes the SARIMA/boosting weight. All tuning and the model choice use validation windows "
             "only; the selected model is then scored once on separate test windows and registered. The "
             "results are published to Blob Storage, where this app reads them.")
    with st.expander("How the pipeline works"):
        st.markdown(
            "- **Compute:** an Azure ML compute cluster that scales to zero between runs\n"
            "- **Environment:** a registered Docker environment with pinned pandas, scikit-learn and statsmodels\n"
            "- **Tracking:** every model step logs validation and test MAE with MLflow; the tuning step logs every "
            "Optuna trial\n"
            "- **Model registry:** the candidate with the lowest validation MAE is registered as `aqi-forecaster`, "
            "with its model card and test scores as tags\n"
            f"- **Code:** [{GITHUB_URL}]({GITHUB_URL})")

    secret = os.environ.get("ADMIN_PASSWORD", "")
    if not secret:
        st.info("Submitting new runs is turned off on this deployment.")
        return
    if not st.session_state.get("admin"):
        st.caption("Starting a run uses paid cloud compute, so it needs the admin password. "
                   "Everything else in the dashboard is open to all visitors.")
        with st.form("login"):
            pw = st.text_input("Admin password", type="password")
            if st.form_submit_button("Unlock"):
                if hmac.compare_digest(pw.encode(), secret.encode()):
                    st.session_state["admin"] = True
                    st.rerun()
                st.error("Wrong password")
        return

    settings = aj.AzureSettings()
    if settings.missing():
        st.error(f"Azure ML settings missing on the server: {', '.join(settings.missing())}")
        return

    inp = pipeline_inputs("azure")
    if st.button("Submit Azure ML pipeline", type="primary", disabled=not inp["ok"]):
        try:
            with st.spinner("Preparing input data and submitting the job"):
                if inp["frames"]:
                    files = {}
                    if inp["with_bundled"]:
                        files.update({f.name: f.read_bytes() for f in RAW.glob("*.csv")})
                    files.update({n: d.to_csv(index=False).encode() for n, d in inp["frames"].items()})
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                    folder = get_store().upload(f"{storage.UPLOADS}/{stamp}-{uuid.uuid4().hex[:6]}", files)
                    raw_path, source = settings.datastore_uri(folder), "upload"
                else:
                    raw_path, source = aj.RAW_DATA_ASSET, "bundled"
                ml = aj.get_ml_client(settings)
                job = aj.build_pipeline(aj.load_components(ml, registered=True), settings, raw_path,
                                        inp["horizon"], n_test_folds=inp["folds"], source=source)
                name, url = aj.submit(ml, job)
            st.session_state["last_job"] = name
            st.success(f"Submitted job **{name}**. [Open in Azure ML studio]({url})")
        except Exception as e:
            st.error("Could not submit the job.")
            st.exception(e)

    st.divider()
    st.subheader("Job status")
    job_name = st.text_input("Job name", value=st.session_state.get("last_job", ""),
                             help="Filled in automatically after a submission")
    if job_name and st.button("Check status"):
        try:
            status, url = aj.job_status(aj.get_ml_client(settings), job_name)
        except Exception as e:
            st.exception(e)
            return
        if status == "Completed":
            st.success(f"{job_name}: Completed. [Studio]({url})")
            st.cache_data.clear()
            st.button("Load the new results")
        elif status in aj.FAILED_STATES:
            st.error(f"{job_name}: {status}. Check the logs in [Azure ML studio]({url}).")
        else:
            st.info(f"{job_name}: {status}. A run takes about 15 to 25 minutes including compute start-up. "
                    f"[Follow it in Azure ML studio]({url})")


def run_ui():
    if MODE == "azure":
        azure_run_ui()
    else:
        local_run_ui()


def band_layer(ymax):
    b = BANDS[BANDS.lo < ymax].copy()
    b["hi"] = b.hi.clip(upper=ymax)
    return alt.Chart(b).mark_rect(opacity=0.12).encode(
        y=alt.Y("lo:Q", title="AQI"), y2="hi:Q",
        color=alt.Color("Category:N", scale=alt.Scale(domain=list(CAT_COLORS), range=list(CAT_COLORS.values())),
                        legend=alt.Legend(title="AQI category", orient="bottom")),
    )


try:
    daily, forecast, backtest, comparison, run_info = load()
except Exception as e:  # storage not reachable
    st.title("Air Quality Index Dashboard")
    st.error(f"Could not load results from {MODE} storage.")
    st.exception(e)
    st.stop()

st.title("Air Quality Index Dashboard")
if daily is None:
    st.warning("No results found yet. Run the pipeline to create them.")
    run_ui()
    st.stop()

stations = daily.drop_duplicates("StationId").sort_values("StationId").Station.tolist()
st.caption(f"Daily CPCB AQI calculated from PM2.5, PM10, NO2, CO and O3 for {len(stations)} stations, "
           f"{daily.Date.min():%d %b %Y} to {daily.Date.max():%d %b %Y}"
           + (f", with a {forecast.h.max()} day forecast." if forecast is not None else "."))
if run_info and run_info.get("job_name", "local") != "local":
    st.caption(f"Results produced by Azure ML pipeline job `{run_info['job_name']}` "
               f"on {run_info['finished_utc']} ({run_info['source']} data). [Source code]({GITHUB_URL})")

with st.sidebar:
    st.header("Filters")
    station = st.selectbox("Station", stations, index=0)
    d0, d1 = daily.Date.min().date(), daily.Date.max().date()
    date_range = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    if not isinstance(date_range, (list, tuple)) or len(date_range) != 2:
        date_range = (d0, d1)
    show_imputed = st.checkbox("Mark days with imputed values", value=False)

start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
sel = daily[(daily.Station == station) & daily.Date.between(start, end)]
period = daily[daily.Date.between(start, end)]

# headline numbers
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean AQI", f"{sel.AQI.mean():.0f}", help="Mean of daily AQI in the selected range")
c2.metric("Days with AQI above 100", int((sel.AQI > 100).sum()), help=f"Out of {len(sel)} days")
c3.metric("Worst day", f"{sel.AQI.max():.0f}", sel.loc[sel.AQI.idxmax(), "Date"].strftime("%d %b %Y"), delta_color="off")
c4.metric("Most common dominant pollutant", sel.Dominant.mode().iat[0])

tab_hist, tab_cmp, tab_fc, tab_eval, tab_calc, tab_run = st.tabs(
    ["Station history", "Compare stations", "Forecast", "Model evaluation", "AQI calculator", "Run pipeline"])

with tab_hist:
    ymax = max(150, float(sel.AQI.max()) * 1.05)
    line = alt.Chart(sel).mark_line(color="#0b0b0b", strokeWidth=1.4).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("AQI:Q", title="AQI", scale=alt.Scale(domain=[0, ymax])),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("AQI:Q", format=".0f"), "Category:N", "Dominant:N"],
    )
    layers = [band_layer(ymax), line]
    if show_imputed:
        layers.append(alt.Chart(sel[sel.n_imputed > 0]).mark_point(color="#eb6834", size=18, filled=True).encode(
            x="Date:T", y="AQI:Q", tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "n_imputed:Q"]))
    st.altair_chart(alt.layer(*layers).properties(height=340, title=f"Daily AQI - {station}"), width="stretch")

    left, right = st.columns(2)
    with left:
        si = sel.melt(id_vars="Date", value_vars=[f"SI_{p}" for p in aqi.POLLUTANTS], var_name="Pollutant", value_name="Sub-index")
        si["Pollutant"] = si.Pollutant.str.replace("SI_", "")
        monthly_si = si.groupby([pd.Grouper(key="Date", freq="MS"), "Pollutant"])["Sub-index"].mean().reset_index()
        st.altair_chart(alt.Chart(monthly_si).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("Date:T", title=None), y="Sub-index:Q",
            color=alt.Color("Pollutant:N", scale=alt.Scale(domain=aqi.POLLUTANTS, range=aqi.SERIES[:5])),
            tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Pollutant:N", alt.Tooltip("Sub-index:Q", format=".0f")],
        ).properties(height=280, title="Monthly mean sub-index by pollutant"), width="stretch")
    with right:
        cats = sel.Category.value_counts().reindex(aqi.CATEGORY_ORDER, fill_value=0).reset_index()
        cats.columns = ["Category", "Days"]
        st.altair_chart(alt.Chart(cats).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Category:N", sort=aqi.CATEGORY_ORDER, title=None), x="Days:Q",
            color=alt.Color("Category:N", scale=alt.Scale(domain=list(CAT_COLORS), range=list(CAT_COLORS.values())), legend=None),
            tooltip=["Category:N", "Days:Q"],
        ).properties(height=280, title="Days in each AQI category"), width="stretch")

with tab_cmp:
    means = period.groupby(["Station", "Region"]).agg(AQI=("AQI", "mean"), Above100=("AQI", lambda s: int((s > 100).sum()))).reset_index()
    st.altair_chart(alt.Chart(means).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Station:N", sort="-x", title=None), x=alt.X("AQI:Q", title="Mean AQI"),
        color=alt.Color("Region:N", scale=alt.Scale(domain=REGION_DOMAIN, range=aqi.SERIES[:3])),
        tooltip=["Station:N", "Region:N", alt.Tooltip("AQI:Q", format=".1f"), alt.Tooltip("Above100:Q", title="Days above 100")],
    ).properties(height=380, title="Mean AQI in the selected range"), width="stretch")

    heat = period.assign(Month=period.Date.dt.strftime("%m %b")).groupby(["Station", "Month"]).AQI.mean().reset_index()
    st.altair_chart(alt.Chart(heat).mark_rect().encode(
        x=alt.X("Month:O", title=None), y=alt.Y("Station:N", title=None),
        color=alt.Color("AQI:Q", scale=alt.Scale(range=aqi.BLUES), title="Mean AQI"),
        tooltip=["Station:N", "Month:O", alt.Tooltip("AQI:Q", format=".0f")],
    ).properties(height=380, title="Mean AQI by month"), width="stretch")

with tab_fc:
    if forecast is None:
        st.info("No forecast yet. Use the Run pipeline tab to create one.")
    else:
        f = forecast[forecast.Station == station]
        hist = daily[(daily.Station == station) & (daily.Date > daily.Date.max() - pd.Timedelta(days=60))]
        ymax = max(150, float(max(f.AQI_high.max(), hist.AQI.max())) * 1.05)
        band = alt.Chart(f).mark_area(opacity=0.25, color=aqi.SERIES[0]).encode(x="Date:T", y="AQI_low:Q", y2="AQI_high:Q")
        fline = alt.Chart(f).mark_line(color=aqi.SERIES[0], strokeWidth=2).encode(
            x="Date:T", y=alt.Y("AQI_forecast:Q", title="AQI", scale=alt.Scale(domain=[0, ymax])),
            tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("AQI_forecast:Q", title="Forecast", format=".0f"),
                     alt.Tooltip("AQI_low:Q", title="Low (10%)", format=".0f"), alt.Tooltip("AQI_high:Q", title="High (90%)", format=".0f"), "Category:N"])
        hline = alt.Chart(hist).mark_line(color="#52514e", strokeWidth=1.3).encode(
            x=alt.X("Date:T", title=None), y="AQI:Q", tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("AQI:Q", format=".0f")])
        st.altair_chart(alt.layer(band_layer(ymax), hline, band, fline).properties(
            height=340, title=f"Last 60 days and {f.h.max()} day forecast - {station}"), width="stretch")
        note = "Shaded blue area: approximate 80% prediction interval."
        fest = [d for d in pipeline.FESTIVALS if f.Date.min() <= d <= f.Date.max()]
        if fest:
            note += " Festival days in this window (Bhogi / Deepavali): " + ", ".join(d.strftime("%d %b %Y") for d in fest) + "."
        if "Model" in f.columns:
            note += f" Model: {f.Model.iat[0]}."
        st.caption(note)
        st.caption("How the models were tuned, compared and tested is in the **Model evaluation** tab.")

        if backtest is not None:
            st.subheader("How accurate were past forecasts? (test windows)")
            models = sorted(backtest.Model.unique())
            chosen = st.multiselect("Models", models, default=[m for m in ["Gradient boosting (final)", "SARIMA",
                                                                    "Baseline: persistence", "Gradient boosting",
                                                                    "Persistence"] if m in models][:3])
            chosen = [m for m in models if m in chosen]
            b = backtest[(backtest.Station == station) & backtest.Model.isin(chosen)]
            act = b.drop_duplicates("Date")[["Date", "Actual"]]
            base = alt.Chart(act).mark_line(color="#0b0b0b", strokeWidth=1.4).encode(x=alt.X("Date:T", title=None), y=alt.Y("Actual:Q", title="AQI", scale=alt.Scale(zero=True)))
            preds = alt.Chart(b).mark_line(strokeWidth=1.8).encode(
                x="Date:T", y="Pred:Q", detail="Fold:N",
                color=alt.Color("Model:N", scale=alt.Scale(domain=chosen, range=[MODEL_COLORS.get(m, "#898781") for m in chosen])),
                tooltip=["Model:N", alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("Pred:Q", format=".0f"), alt.Tooltip("Actual:Q", format=".0f")])
            st.altair_chart(alt.layer(base, preds).properties(height=300), width="stretch")
            bs = backtest[backtest.Station == station]
            if "Observed" in bs:
                bs = bs[bs.Observed.astype(bool)]
            err = bs.assign(AE=lambda d: (d.Actual - d.Pred).abs()).groupby("Model").AE.mean().sort_values()
            st.dataframe(err.round(1).rename("Test MAE at this station (measured days)").to_frame(), width="stretch")

with tab_eval:
    ev, hz, events, card = load_evaluation()
    if ev is None or comparison is None or "Role" not in comparison:
        st.info("No evaluation report yet. Run the pipeline to create one.")
    else:
        best = ev["best"]
        row = comparison.loc[best["model"]]
        st.markdown(f"**Selected model: {best['model']}** (lowest validation MAE). Scores below are on the "
                    f"test windows, which were not used for any tuning or selection.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test MAE", f"{row.MAE:.1f}", help="Mean absolute error in AQI points")
        m1.caption(f"95% CI {row['MAE 95% CI low']:.1f} to {row['MAE 95% CI high']:.1f}")
        if "Skill vs best baseline (%)" in comparison:
            m2.metric("Better than best baseline", f"{row['Skill vs best baseline (%)']:.1f}%",
                      help=f"Lower MAE than {ev['best_baseline']}")
            m2.caption(f"Diebold-Mariano p = {row['DM p-value']:.3f}")
        if "MASE" in comparison:
            m3.metric("MASE", f"{row.MASE:.2f}", help="Error relative to a 7-day seasonal naive forecast (below 1 is better)")
        if ev.get("intervals"):
            iv = ev["intervals"]
            m4.metric("80% interval coverage", f"{iv['coverage']:.0%}", help="Share of measured values inside the interval")
            m4.caption(f"mean width {iv['mean_width']:.0f} AQI points")

        with st.expander("How the evaluation works", expanded=False):
            st.markdown(
                f"- **Validation windows** (tuning and model choice): {', '.join(ev['splits']['val'])}, "
                f"{ev['horizon']} days each\n"
                f"- **Test windows** (scored once): {', '.join(ev['splits']['test'])}, {ev['horizon']} days each\n"
                "- Each window is forecast by a model fitted only on data before it; gaps in the data are refilled "
                "using only that earlier data\n"
                "- Only days whose pollutant readings were all measured are scored\n"
                "- Baselines are reference forecasts only and are never selected\n"
                "- The MAE interval comes from a 7-day block bootstrap; the Diebold-Mariano test checks whether the "
                "difference from the best baseline is larger than chance")

        st.subheader("All models on the test windows")
        cols = [c for c in ["Role", "Validation MAE", "MAE", "MAE 95% CI low", "MAE 95% CI high", "RMSE", "MASE",
                            "Bias", "Category acc", "Within 1 category", "Skill vs best baseline (%)", "DM p-value"]
                if c in comparison]
        st.dataframe(comparison[cols].round(2), width="stretch")

        if hz is not None:
            keep = [m for m in comparison.index if comparison.loc[m, "Role"] == "candidate"] + [ev["best_baseline"]]
            hz = hz[hz.Model.isin(keep)]
            st.altair_chart(alt.Chart(hz).mark_line(strokeWidth=2).encode(
                x=alt.X("h:Q", title="Days ahead"), y=alt.Y("MAE:Q", title="Test MAE (AQI points)"),
                color=alt.Color("Model:N", scale=alt.Scale(domain=keep, range=[MODEL_COLORS.get(m, "#898781") for m in keep])),
                tooltip=["Model:N", "h:Q", alt.Tooltip("MAE:Q", format=".1f"), "n:Q"],
            ).properties(height=300, title="Error by forecast horizon"), width="stretch")

        if events is not None:
            st.subheader("Catching high-pollution days")
            e = events.copy()
            e["Threshold"] = "AQI above " + e.Threshold.astype(str)
            st.dataframe(e.set_index(["Threshold", "Model"])[["Actual days", "Predicted days", "Precision", "Recall", "F1"]]
                         .round(2), width="stretch")

        if card:
            with st.expander("Model card"):
                st.markdown(card)

with tab_calc:
    st.write("Enter 24 hour average concentrations to see the CPCB sub-indices and the overall AQI.")
    cols = st.columns(5)
    defaults = {"PM2.5": 40.0, "PM10": 80.0, "NO2": 25.0, "CO": 0.8, "O3": 30.0}
    units = {"PM2.5": "ug/m3", "PM10": "ug/m3", "NO2": "ug/m3", "CO": "mg/m3", "O3": "ug/m3"}
    vals = {p: c.number_input(f"{p} ({units[p]})", min_value=0.0, value=defaults[p], step=0.1 if p == "CO" else 1.0)
            for p, c in zip(aqi.POLLUTANTS, cols)}
    r = aqi.compute_aqi(pd.DataFrame([vals])).iloc[0]
    a, b = st.columns([1, 2])
    a.metric("AQI", f"{r.AQI:.0f}", r.Category, delta_color="off")
    a.write(f"Dominant pollutant: **{r.Dominant}**")
    b.dataframe(pd.DataFrame({"Concentration": [vals[p] for p in aqi.POLLUTANTS],
                              "Sub-index": [round(r[f'SI_{p}'], 1) for p in aqi.POLLUTANTS]}, index=aqi.POLLUTANTS),
                width="stretch")

with tab_run:
    run_ui()
