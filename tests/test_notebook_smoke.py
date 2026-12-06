"""Runs every cell of the Colab notebook on CPU with the tiny random model (SMOKE mode).

It checks the notebook and the package still fit together: names, arguments, files written
by one section and read by the next. The verdicts are meaningless. The notebook writes
config.json, data/cases.json and results/, so it runs in a temporary copy of the repo.
"""
import shutil

import pytest

from conftest import ROOT

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")
pytest.importorskip("matplotlib")
pytest.importorskip("torch")


def test_notebook_runs_end_to_end(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    shutil.copytree(ROOT, repo, ignore=shutil.ignore_patterns(".git", "results", "__pycache__", "*.pt"))
    (repo / "results").mkdir()
    monkeypatch.setenv("HONESTCHECK_SMOKE", "1")
    nb = nbformat.read(repo / "notebooks" / "HonestCheck_Colab.ipynb", as_version=4)
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(repo)}}).execute()

    for name in ["filter_log.csv", "kept_questions.json",
                 "E0.a_pressure.csv", "E0.b_filler_control.csv",
                 "E4.a_test_plain.csv", "E4.a_test_system_prompt.csv", "E4.a_baselines.csv",
                 "E1.a_vectors.pt", "E1.b_coarse_sweep.csv", "E1.c_cave_rate_by_layer.png",
                 "E2.c_fine_sweep_v.csv", "E2.d_vectors_subtract_neutral.pt",
                 "E2.d_fine_sweep_subtract_neutral.csv", "E2.e_fine_sweep_both.csv",
                 "E4.b_test_steered.csv", "E4.b_table.csv", "E4.b_table.md", "E4.c_scores.png",
                 "E3.a_val_meter.csv", "E3.b_test_meter.csv", "E3.b_test_comment_effect.csv",
                 "E3.b_meter_auroc.csv", "E3.b_meter_effects.csv", "E3.b_meter_table.md",
                 "E3.c_meter_roc.png", "E3.c_meter_effects.png"]:
        assert (repo / "results" / name).exists(), name
    import json
    cfg = json.loads((repo / "config.json").read_text())
    assert cfg["layer"] is not None and cfg["meter_range"] is not None and "threshold" not in cfg
