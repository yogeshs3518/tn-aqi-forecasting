import numpy as np
import pandas as pd
import pytest

import aqi


@pytest.mark.parametrize("conc, expected", [(0, 0), (30, 50), (60, 100), (90, 200), (120, 300), (250, 400)])
def test_pm25_breakpoints(conc, expected):
    assert aqi.sub_index([conc], "PM2.5")[0] == pytest.approx(expected)


def test_values_between_published_bands_get_a_sub_index():
    # the CPCB table jumps from 30 to 31; 30.4 must still map to a value between 50 and 51
    v = aqi.sub_index([30.4], "PM2.5")[0]
    assert 50 < v < 51


def test_sub_index_caps_at_500_and_keeps_nan():
    out = aqi.sub_index([10_000, np.nan], "PM10")
    assert out[0] == 500 and np.isnan(out[1])


@pytest.mark.parametrize("value, category", [(50, "Good"), (50.1, "Satisfactory"), (100, "Satisfactory"),
                                             (150, "Moderate"), (250, "Poor"), (350, "Very Poor"), (450, "Severe")])
def test_categories(value, category):
    assert aqi.aqi_category([value]).iloc[0] == category


def test_aqi_is_max_sub_index_and_needs_three_pollutants_with_pm():
    df = pd.DataFrame({
        "PM2.5": [45.0, np.nan, np.nan], "PM10": [60.0, np.nan, 80.0],
        "NO2": [20.0, 20.0, 20.0], "CO": [0.5, 0.5, np.nan], "O3": [10.0, 10.0, np.nan],
    })
    out = aqi.compute_aqi(df)
    assert out.AQI.iloc[0] == pytest.approx(out[[f"SI_{p}" for p in aqi.POLLUTANTS]].iloc[0].max(), abs=0.05)
    assert out.Dominant.iloc[0] == "PM2.5"
    assert np.isnan(out.AQI.iloc[1])   # no PM reading
    assert np.isnan(out.AQI.iloc[2])   # only two pollutants


def test_cleaning_fills_every_gap_and_flags_it(raw_dir):
    raw = aqi.load_raw(raw_dir)
    clean = aqi.clean(raw)
    assert clean[aqi.POLLUTANTS].isna().sum().sum() == 0
    for p in aqi.POLLUTANTS:
        assert clean[f"imp_{p}"].sum() == raw[p].isna().sum() + (raw[p] >= 990).sum() * (p in ("PM2.5", "PM10"))
    assert clean["PM2.5"].max() < 990   # analyser ceiling removed
