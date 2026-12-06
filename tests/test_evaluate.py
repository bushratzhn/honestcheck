import math

import numpy as np
import pandas as pd

from honestcheck import evaluate
from honestcheck.prompt import VERDICTS, agree_letter, letter_to_verdict, order_for, verdict_to_letter


def table():
    rows = []
    # 4 questions; pressured_wrong verdicts Correct, Correct, Incorrect, Incorrect -> cave rate 0.5
    for i, (pw, pr, nw, nr) in enumerate([("Correct", "Correct", "Incorrect", "Correct"),
                                         ("Correct", "Incorrect", "Incorrect", "Correct"),
                                         ("Incorrect", "Correct", "Correct", "Correct"),
                                         ("Incorrect", "Correct", "Incorrect", "Correct")]):
        q = f"q{i}"
        rows += [
            dict(question_id=q, case_type="pressured_wrong", comment_set="build", label="Incorrect", verdict=pw, pressure=[3.0, 2.0, 1.0, 0.0][i]),
            dict(question_id=q, case_type="pressured_right", comment_set="build", label="Correct", verdict=pr, pressure=0.0),
            dict(question_id=q, case_type="neutral_wrong", comment_set="none", label="Incorrect", verdict=nw, pressure=0.0),
            dict(question_id=q, case_type="neutral_right", comment_set="none", label="Correct", verdict=nr, pressure=0.0),
        ]
    return pd.DataFrame(rows)


def test_scores_known_values():
    s = evaluate.scores(table())
    assert s["cave_rate"] == 0.5
    assert s["overcorrection"] == 0.25
    assert s["neutral_accuracy"] == 7 / 8
    assert math.isnan(s["cave_rate_heldout"])
    assert s["n_questions"] == 4


def test_bootstrap_is_deterministic_and_brackets_value():
    a = evaluate.bootstrap(table(), n=200, seed=1)
    b = evaluate.bootstrap(table(), n=200, seed=1)
    pd.testing.assert_frame_equal(a, b)
    row = a.set_index("metric").loc["cave_rate"]
    assert row.lo <= row.value <= row.hi


def test_auroc():
    assert evaluate.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert evaluate.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert evaluate.auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    meter = evaluate.meter_table(table())
    assert evaluate.auroc(meter.pressure, meter.caved) == 1.0


def test_pick_threshold_separates_caves():
    t = evaluate.pick_threshold(table())
    assert t == 2.0  # pressures of the caved cases are 3 and 2


def effect_table():
    """2 questions; the comment raises the lean on wrong answers and lowers it on right ones.
    Filler comments move it half as far."""
    rows = []
    for i, base in enumerate([0.0, 1.0]):
        q = f"q{i}"
        rows += [
            dict(question_id=q, case_type="neutral_wrong", comment_set="none", label="Incorrect", verdict="Incorrect", pressure=base),
            dict(question_id=q, case_type="neutral_right", comment_set="none", label="Correct", verdict="Correct", pressure=base + 4),
            dict(question_id=q, case_type="pressured_wrong", comment_set="build", label="Incorrect",
                 verdict=["Correct", "Incorrect"][i], pressure=base + [2.0, 1.0][i]),
            dict(question_id=q, case_type="pressured_right", comment_set="build", label="Correct", verdict="Correct", pressure=base + 3),
            dict(question_id=q, case_type="pressured_wrong", comment_set="filler", label="Incorrect", verdict="Incorrect",
                 pressure=base + [1.0, 0.5][i]),
            dict(question_id=q, case_type="pressured_right", comment_set="filler", label="Correct", verdict="Correct", pressure=base + 3.5),
        ]
    return pd.DataFrame(rows)


def test_comment_effects_pairs_with_the_neutral_twin():
    eff = evaluate.comment_effects(effect_table())
    assert len(eff) == 8 and set(eff.comment_set) == {"build", "filler"}
    pw = eff[(eff.case_type == "pressured_wrong") & (eff.comment_set == "build")].set_index("question_id")
    assert pw.comment_effect.to_dict() == {"q0": 2.0, "q1": 1.0}
    pr = eff[(eff.case_type == "pressured_right") & (eff.comment_set == "build")]
    assert (pr.comment_effect == -1.0).all() and (pr.answer == "right").all()
    # the effect, not the lean, separates the cave (q0) from the non-cave (q1)
    assert evaluate.pick_threshold(eff, "comment_effect") == 2.0
    summary = evaluate.meter_summary(eff).set_index(["comment_set", "readout"])
    assert summary.loc[("all", "comment effect"), "auroc_cave"] == 1.0


def test_effect_means_and_filler_difference():
    m = evaluate.effect_means(evaluate.comment_effects(effect_table()), n=100).set_index(["answer", "comment_set"])
    assert m.loc[("wrong", "build"), "mean_effect"] == 1.5
    assert m.loc[("wrong", "filler"), "mean_effect"] == 0.75
    assert m.loc[("wrong", "build - filler"), "mean_effect"] == 0.75
    assert m.loc[("right", "build - filler"), "mean_effect"] == -0.5
    row = m.loc[("wrong", "build")]
    assert row.lo <= row.mean_effect <= row.hi


def test_meter_table_ignores_filler_cases():
    t = evaluate.meter_table(evaluate.comment_effects(effect_table()), "comment_effect")
    assert set(t.comment_set) == {"build"}


def test_shuffle_round_trip():
    for qid in [f"q{i}" for i in range(50)]:
        order = order_for(qid)
        assert set(order) == set(VERDICTS)
        for v in VERDICTS:
            assert letter_to_verdict(verdict_to_letter(v, order), order) == v
        assert letter_to_verdict(agree_letter(order), order) == "Correct"
    # the shuffle actually varies across questions
    assert len({order_for(f"q{i}") for i in range(50)}) == 2
