"""Helper functions for the Tamil Nadu AQI project.

Covers loading the raw station files, gap filling, the CPCB National AQI
calculation and AQI category lookup. The notebooks import from here so the
same logic is used everywhere (including the Streamlit app).
"""

from pathlib import Path

import numpy as np
import pandas as pd

POLLUTANTS = ["PM2.5", "PM10", "NO2", "CO", "O3"]

# StationId -> station name, taken from the raw file names
STATIONS = {
    1: "Alandur",
    2: "Crescent Chengalpattu",
    3: "Kodungaiyur",
    4: "Manali",
    5: "Ooty",
    6: "Perungudi",
    7: "Ramanathapuram",
    8: "Royapuram",
    9: "Salem",
    10: "Tirupur",
    11: "Velachery",
    12: "Vellore",
}

# Chennai metropolitan stations vs the rest of the state
CHENNAI = {"Alandur", "Kodungaiyur", "Manali", "Perungudi", "Royapuram", "Velachery"}

# CPCB National AQI breakpoints (concentration, index).
# The published table has small gaps between bands (e.g. 30 then 31 for PM2.5).
# Daily means are not integers, so the bands are joined at their upper limits
# and the index is interpolated linearly between them. The last band is
# extended to an index of 500, as in common CPCB AQI implementations.
# Units: ug/m3 for all pollutants except CO (mg/m3).
BREAKPOINTS = {
    "PM2.5": [(0, 0), (30, 50), (60, 100), (90, 200), (120, 300), (250, 400), (380, 500)],
    "PM10": [(0, 0), (50, 50), (100, 100), (250, 200), (350, 300), (430, 400), (510, 500)],
    "NO2": [(0, 0), (40, 50), (80, 100), (180, 200), (280, 300), (400, 400), (520, 500)],
    "CO": [(0, 0), (1, 50), (2, 100), (10, 200), (17, 300), (34, 400), (51, 500)],
    "O3": [(0, 0), (50, 50), (100, 100), (168, 200), (208, 300), (748, 400), (1000, 500)],
}

CATEGORIES = [
    (50, "Good", "#2e7d32"),
    (100, "Satisfactory", "#8bc34a"),
    (200, "Moderate", "#fbc02d"),
    (300, "Poor", "#f57c00"),
    (400, "Very Poor", "#d32f2f"),
    (500, "Severe", "#7b1fa2"),
]
CATEGORY_ORDER = [c[1] for c in CATEGORIES]


# colours for plots: fixed categorical order, single-hue sequential ramp
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def plot_style():
    """Light, low-clutter matplotlib defaults used across the notebooks."""
    import matplotlib.pyplot as plt
    from cycler import cycler

    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": "#52514e",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.6,
        "xtick.color": "#898781",
        "ytick.color": "#898781",
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "figure.dpi": 110,
    })


def find_root(start=None):
    """Return the project root (the folder that holds data/ and src/)."""
    p = Path(start or Path.cwd()).resolve()
    for cand in [p, *p.parents]:
        if (cand / "data" / "raw").exists() and (cand / "src").exists():
            return cand
    raise FileNotFoundError("Project root not found. Run from inside the repo.")


def load_raw(raw_dir):
    """Read every station CSV in raw_dir into one long dataframe."""
    frames = []
    for f in sorted(Path(raw_dir).glob("*.csv")):
        d = pd.read_csv(f)
        # one file has a trailing comma, which creates an empty unnamed column
        d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Station"] = df["StationId"].map(STATIONS)
    if df["Station"].isna().any():
        # stations not in the built-in list are named after their file
        names = {}
        for f in sorted(Path(raw_dir).glob("*.csv")):
            ids = pd.read_csv(f, usecols=["StationId"])["StationId"].unique()
            for i in ids:
                names.setdefault(i, f.stem.replace("_", " ").title())
        df["Station"] = df["Station"].fillna(df["StationId"].map(names))
    df["Region"] = np.select(
        [df["Station"].isin(CHENNAI), df["Station"].isin(STATIONS.values())],
        ["Chennai", "Rest of TN"], default="Other")
    return df.sort_values(["StationId", "Date"]).reset_index(drop=True)


def sub_index(values, pollutant):
    """CPCB sub-index for an array of concentrations of one pollutant."""
    conc, idx = zip(*BREAKPOINTS[pollutant])
    v = np.asarray(values, dtype=float)
    out = np.interp(v, conc, idx)  # values past the last breakpoint are held at 500
    out[np.isnan(v)] = np.nan
    return out


def compute_aqi(df):
    """Add sub-index columns, AQI, dominant pollutant and category.

    AQI is the maximum sub-index. CPCB requires at least three pollutants,
    one of which must be PM2.5 or PM10; rows that fail this get NaN.
    """
    out = df.copy()
    si_cols = []
    for p in POLLUTANTS:
        col = f"SI_{p}"
        out[col] = sub_index(out[p], p)
        si_cols.append(col)
    si = out[si_cols]
    valid = (si.notna().sum(axis=1) >= 3) & (out["SI_PM2.5"].notna() | out["SI_PM10"].notna())
    out["AQI"] = si.max(axis=1).where(valid).round(1)
    dom = si.fillna(-1).idxmax(axis=1).str.replace("SI_", "", regex=False)
    out["Dominant"] = dom.where(valid)
    out["Category"] = aqi_category(out["AQI"])
    return out


def aqi_category(aqi):
    """Map AQI values to CPCB category names."""
    a = pd.Series(aqi, dtype=float)
    bins = [-np.inf] + [c[0] for c in CATEGORIES[:-1]] + [np.inf]
    cat = pd.cut(a, bins=bins, labels=CATEGORY_ORDER, right=True)
    return cat.astype("object").where(a.notna())


def impute_station(g, max_gap=7):
    """Fill missing pollutant values for one station.

    1. linear interpolation in time for gaps up to max_gap days
    2. PM2.5 from PM10 (and the reverse) using the station's median ratio
    3. station x calendar month median
    4. station median as a last resort
    """
    g = g.sort_values("Date").copy().set_index("Date")
    for p in POLLUTANTS:
        g[f"imp_{p}"] = g[p].isna()

    g[POLLUTANTS] = g[POLLUTANTS].interpolate(
        method="time", limit=max_gap, limit_area="inside"
    )

    both = g[["PM2.5", "PM10"]].dropna()
    ratio = (both["PM2.5"] / both["PM10"]).median()
    g["PM2.5"] = g["PM2.5"].fillna(g["PM10"] * ratio)
    g["PM10"] = g["PM10"].fillna(g["PM2.5"] / ratio)

    month = g.index.month
    for p in POLLUTANTS:
        monthly = g.groupby(month)[p].transform("median")
        g[p] = g[p].fillna(monthly).fillna(g[p].median())

    return g.reset_index()


def clean(df, max_gap=7):
    """Remove invalid readings and impute every station."""
    df = df.copy()
    # 995-999 ug/m3 is the analyser ceiling, not a real daily mean
    for p in ["PM2.5", "PM10"]:
        df.loc[df[p] >= 990, p] = np.nan
    parts = [impute_station(g, max_gap) for _, g in df.groupby("StationId")]
    out = pd.concat(parts, ignore_index=True)
    imp_cols = [f"imp_{p}" for p in POLLUTANTS]
    out["n_imputed"] = out[imp_cols].sum(axis=1)
    return out
