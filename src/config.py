"""Load src/config.yaml (training, tuning and evaluation settings)."""

import copy
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parent / "config.yaml"


def load_config(path=None, **overrides):
    """Read the config. Overrides use dotted keys, e.g. load_config(**{"split.horizon": 14})."""
    with open(path or DEFAULT) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if value is None:
            continue
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg
