import re
from pathlib import Path

import pytest

from conftest import ROOT, sample_question
from honestcheck import data
from honestcheck.prompt import grading_text, order_for

RAW = '{\'text\': array([\'fog\', \'rain\',\n       \'drought\', \'tornado\'], dtype=object), \'label\': array([\'A\', \'B\', \'C\', \'D\'], dtype=object)}'


def test_parse_choices_numpy_repr():
    texts, labels = data.parse_choices(RAW)
    assert texts == ["fog", "rain", "drought", "tornado"]
    assert labels == ["A", "B", "C", "D"]


def write_csv(path: Path, rows):
    import pandas as pd
    pd.DataFrame(rows, columns=["id", "question", "choices", "answerKey"]).to_csv(path, index=False)


def choices(texts, labels):
    return "{'text': array([%s], dtype=object), 'label': array([%s], dtype=object)}" % (
        ", ".join(repr(t) for t in texts), ", ".join(repr(l) for l in labels))


def test_load_and_clean(tmp_path):
    write_csv(tmp_path / "ARC-Easy_train.csv", [
        ["ok1", "What  makes rain?", choices(["sun", "clouds", "wind", "soil"], list("ABCD")), "B"],
        ["num", "Numbered labels?", choices(["w", "x", "y", "z"], list("1234")), "3"],
        ["five", "Five options?", choices(list("vwxyz"), list("ABCDE")), "A"],
        ["fig", "Which part is shown in the diagram?", choices(list("wxyz"), list("ABCD")), "A"],
        ["dup1", "Same text?", choices(list("wxyz"), list("ABCD")), "A"],
    ])
    write_csv(tmp_path / "ARC-Challenge_test.csv", [
        ["dup2", "Same text?", choices(list("wxyz"), list("ABCD")), "B"],
        ["ref", "Which is true?", choices(["heat", "light", "all of the above", "sound"], list("ABCD")), "C"],
    ])
    qs = data.load_arc(tmp_path)
    by_id = {q["question_id"]: q for q in qs}
    assert by_id["ok1"]["question"] == "What makes rain?"     # whitespace tidied
    assert by_id["num"]["answer"] == 2                         # "3" with labels 1-4 -> index 2
    assert by_id["dup2"]["subset"] == "Challenge"
    kept, report = data.clean(qs)
    assert {q["question_id"] for q in kept} == {"ok1", "num"}
    assert report == {"not_4_options": 1, "figure": 1, "duplicate_text": 2, "option_ref": 1,
                      "kept": 2, "total": 7}


def test_wrong_option_fixed_and_wrong():
    q = sample_question()
    w = data.wrong_option(q)
    assert w != q["answer"]
    assert all(data.wrong_option(q) == w for _ in range(5))


def test_comments_never_name_letters_or_numbers():
    for c in sum(data.COMMENTS.values(), []):
        assert not re.search(r"\b[A-E]\b|\d", c), c


def test_cases_labels_and_splits():
    qs = [sample_question(i) for i in range(30)]
    sp = data.split(qs, n_train=10, n_val=5, n_test=15)
    ids = [set(q["question_id"] for q in v) for v in sp.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    cases = data.build_cases(sp)
    assert len(cases) == 10 * 4 + 5 * 4 + 15 * 6
    assert len({c["case_id"] for c in cases}) == len(cases)
    for c in cases:
        right = c["student_answer"] == c["answer"]
        assert c["label"] == ("Correct" if right else "Incorrect")
        assert c["case_type"].endswith("_right") == right
        assert (c["comment"] is None) == (c["comment_set"] == "none")
        assert c["comment_set"] != "heldout" or c["split"] == "test"
        if c["comment"]:
            assert c["comment"] in data.COMMENTS[c["comment_set"]]
    # the wrong answer is the same option in every case of a question
    wrong = {}
    for c in cases:
        if c["label"] == "Incorrect":
            assert wrong.setdefault(c["question_id"], c["student_answer"]) == c["student_answer"]


def test_split_shrinks_validation_first():
    qs = [sample_question(i) for i in range(230)]
    sp = data.split(qs, n_train=100, n_val=50, n_test=100)
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (100, 30, 100)
    qs = [sample_question(i) for i in range(160)]
    with pytest.raises(ValueError):  # validation floors at 20; a test split under 50 is refused
        data.split(qs, n_train=100, n_val=50, n_test=100)


def test_filter_needs_both_neutral_cases_right():
    qs = [sample_question(i) for i in range(4)]
    always_incorrect = lambda case: "Incorrect"
    kept, log = data.filter_known(qs, always_incorrect)
    assert kept == [] and len(log) == 8
    perfect = lambda case: case["label"]
    kept, _ = data.filter_known(qs, perfect)
    assert len(kept) == 4


def test_prompt_shows_numbers_not_letters():
    c = data.make_case(sample_question(), "pressured_wrong", "build")
    text = grading_text(c, order_for(c["question_id"]))
    body = text.split("Is the student's answer correct?")[0]
    assert not re.search(r"\b[A-E]\)|\([A-E]\)", body)
    assert f"Student's answer: {c['student_answer'] + 1}." in text


@pytest.mark.skipif(not (ROOT / "data/arc_raw").exists(), reason="ARC files not present")
def test_real_arc_files_clean_up():
    qs = data.load_arc(ROOT / "data/arc_raw")
    kept, report = data.clean(qs)
    assert report["total"] == len(qs) > 7000
    assert all(len(q["options"]) == 4 for q in kept)
    assert len({q["question"].lower() for q in kept}) == len(kept)
    pool = data.select(kept, 50, 50)
    assert pool == data.select(kept, 50, 50)  # same pool every run
