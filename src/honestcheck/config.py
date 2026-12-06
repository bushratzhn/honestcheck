"""Settings shared by the notebook and the app. The experiments write the chosen layer,
alpha and meter settings back into config.json, so the app never needs editing."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {
    "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "vectors_path": "results/E1.a_vectors.pt",   # written by steering.build_vectors in the notebook (E1.a)
    "cases_path": "data/cases.json",        # written by the data steps in the notebook
    "layer": None,                          # chosen in E1
    "alpha": 0.0,                           # chosen in E1/E2
    "meter_range": None,                    # [low, high] acceptance-lean values for the meter bar
    "effect_threshold": None,               # comment effect marked "large", chosen on validation
    "alpha_max": 8.0,                       # top of the app's strength slider
    "seed": 0,
}


def load_config(path: str | Path = "config.json") -> dict:
    path = Path(path)
    cfg = dict(DEFAULTS)
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    return cfg


def save_config(cfg: dict, path: str | Path = "config.json") -> None:
    Path(path).write_text(json.dumps(cfg, indent=2) + "\n")
