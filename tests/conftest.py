import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def raw_dir():
    return ROOT / "data" / "raw"


@pytest.fixture(scope="session")
def daily():
    """Processed data for three stations (keeps the tests fast)."""
    df = pd.read_csv(ROOT / "data" / "processed" / "tn_aqi_daily.csv", parse_dates=["Date"])
    return df[df.StationId.isin([1, 5, 9])].reset_index(drop=True)
