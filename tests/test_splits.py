import pandas as pd
import pytest

import models as M


def test_consecutive_windows_are_ordered_and_touch(daily):
    s = M.make_splits(daily, 28, 4, 4, layout="consecutive")
    origins = s["val"] + s["test"]
    assert origins == sorted(origins)
    assert all((b - a).days == 28 for a, b in zip(origins, origins[1:]))
    assert s["test"][-1] + pd.Timedelta(days=28) == daily.Date.max()


def test_spread_validation_covers_the_year_before_test(daily):
    s = M.make_splits(daily, 28, 6, 4, min_train_days=250, layout="spread")
    val, test = s["val"], s["test"]
    assert val == sorted(val)
    assert all((b - a).days >= 28 for a, b in zip(val, val[1:]))        # windows never overlap
    assert val[-1] + pd.Timedelta(days=28) <= test[0]                  # validation ends before test starts
    assert (val[0] - daily.Date.min()).days >= 250
    assert len({o.month for o in val}) == 6                            # six different months


def test_not_enough_history_raises(daily):
    with pytest.raises(ValueError):
        M.make_splits(daily, 28, 20, 4, layout="consecutive")
    with pytest.raises(ValueError):
        M.make_splits(daily, 28, 20, 4, min_train_days=250, layout="spread")
