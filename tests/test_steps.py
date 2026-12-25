"""End-to-end run of every pipeline step on three stations with a tiny configuration."""
import json

import pandas as pd
import pytest
import yaml

import steps
from config import DEFAULT


@pytest.mark.slow
def test_pipeline_steps_end_to_end(tmp_path, raw_dir):
    raw = tmp_path / "raw"
    raw.mkdir()
    for f in ["alandur.csv", "ooty.csv", "salem.csv"]:
        (raw / f).write_bytes((raw_dir / f).read_bytes())
    cfg = yaml.safe_load(DEFAULT.read_text())
    cfg["split"].update(horizon=7, n_val_folds=2, n_test_folds=2)
    cfg["models"]["gb_final"].update(n_trials=2)
    space = cfg["models"]["gb_final"]["search_space"]       # small trees keep the test fast
    space["max_iter"] = {"type": "int", "low": 30, "high": 60, "step": 10}
    space["max_leaf_nodes"] = {"type": "int", "low": 8, "high": 15}
    cfg["models"]["sarima"]["grid"] = {"p": [1], "q": [0], "P": [0], "Q": [0]}
    cfg["evaluation"]["bootstrap_reps"] = 50
    c = tmp_path / "config.yaml"
    c.write_text(yaml.safe_dump(cfg))
    t, C = tmp_path, str(c)

    steps.main(["prepare", "--raw", str(raw), "--processed", str(t / "p")])
    for m in ["gb_v1", "gb_final", "sarima"]:
        steps.main(["model", "--model", m, "--processed", str(t / "p"), "--output", str(t / m), "--config", C])
    steps.main(["ensemble", "--processed", str(t / "p"), "--sarima", str(t / "sarima"),
                "--gb-final", str(t / "gb_final"), "--output", str(t / "e"), "--config", C])
    steps.main(["select", "--processed", str(t / "p"), "--gb-v1", str(t / "gb_v1"), "--sarima", str(t / "sarima"),
                "--gb-final", str(t / "gb_final"), "--ensemble", str(t / "e"), "--output", str(t / "s"),
                "--config", C, "--register-name", ""])
    steps.main(["publish", "--processed", str(t / "p"), "--selected", str(t / "s"),
                "--run-out", str(t / "run"), "--latest-out", str(t / "latest")])

    best = json.loads((t / "s" / "best_model.json").read_text())
    table = pd.read_csv(t / "latest" / "model_comparison.csv", index_col=0)
    cands = table[table.Role == "candidate"]
    assert best["model"] == cands["Validation MAE"].idxmin()          # chosen on validation, not test
    assert set(table[table.Role == "baseline"].index) == {"Baseline: persistence", "Baseline: seasonal naive (7)",
                                                         "Baseline: same week last year"}
    fc = pd.read_csv(t / "latest" / "forecast.csv")
    assert len(fc) == 3 * 7 and fc.AQI_forecast.notna().all()
    for f in steps.DASHBOARD_FILES + ["run_info.json", "tn_aqi_daily.csv"]:
        assert (t / "latest" / f).exists(), f
