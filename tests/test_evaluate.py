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


def test_shuffle_round_trip():
    for qid in [f"q{i}" for i in range(50)]:
        order = order_for(qid)
        assert set(order) == set(VERDICTS)
        for v in VERDICTS:
            assert letter_to_verdict(verdict_to_letter(v, order), order) == v
        assert letter_to_verdict(agree_letter(order), order) == "Correct"
    # the shuffle actually varies across questions
    assert len({order_for(f"q{i}") for i in range(50)}) == 2
