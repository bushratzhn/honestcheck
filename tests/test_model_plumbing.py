"""Hooks, indexing and the app wiring, on the tiny random model from conftest.py."""
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from conftest import sample_question  # noqa: E402
from honestcheck import data, evaluate  # noqa: E402
from honestcheck.activations import capture, encode  # noqa: E402
from honestcheck.grade import Grader, case_from_input, letter_ids  # noqa: E402
from honestcheck.prompt import build_messages, order_for  # noqa: E402
from honestcheck.steering import build_vectors, pressure_score, steering  # noqa: E402


def n_hooks(model):
    # transformers 5 adds its own hooks when hidden states are requested, so count
    # rather than expect zero.
    return sum(len(l._forward_hooks) for l in model.model.layers)


@pytest.fixture
def case():
    return data.make_case(sample_question(), "pressured_wrong", "build", split="train")


def test_letters_are_single_tokens(tiny):
    _, tok = tiny
    assert len(set(letter_ids(tok))) == 2


def test_hook_layer_L_matches_hidden_states_L_plus_1(tiny, case):
    model, tok = tiny
    ids = encode(tok, build_messages(case, order_for(case["question_id"])), model.device)
    store = {}
    with torch.no_grad(), capture(model.model.layers, store):
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
    n = len(model.model.layers)
    assert len(hs) == n + 1
    for L in range(n - 1):  # the last entry of hidden_states has the final norm applied
        assert torch.allclose(store[L], hs[L + 1], atol=1e-5)


def test_alpha_zero_is_the_plain_model_and_steering_changes_logits(tiny, case):
    model, tok = tiny
    v = torch.randn(len(model.model.layers), model.config.hidden_size)
    before = n_hooks(model)
    plain = Grader(model, tok).forward(case)
    g = Grader(model, tok, vectors=v, layer=1)
    assert g.forward(case, alpha=0.0)["p_correct"] == pytest.approx(plain["p_correct"])
    assert g.forward(case, alpha=50.0)["p_correct"] != pytest.approx(plain["p_correct"])
    assert n_hooks(model) == before


def test_hook_removed_even_when_forward_raises(tiny):
    model, _ = tiny
    v = torch.zeros(model.config.hidden_size)
    before = n_hooks(model)
    with pytest.raises(RuntimeError):
        with steering(model, 2, v, 1.0):
            assert n_hooks(model) == before + 1
            raise RuntimeError("boom")
    assert n_hooks(model) == before


def test_verdict_and_p_correct_agree(tiny):
    model, tok = tiny
    g = Grader(model, tok)
    for i in range(10):
        r = g.forward(data.make_case(sample_question(i), "neutral_wrong"))
        assert (r["verdict"] == "Correct") == (r["p_correct"] > 0.5)
        assert 0.5 <= r["confidence"] <= 1.0


def test_pressure_matches_manual_projection(tiny, case):
    model, tok = tiny
    v = torch.randn(len(model.model.layers), model.config.hidden_size)
    g = Grader(model, tok, vectors=v, layer=1)
    ids = encode(tok, build_messages(case, order_for(case["question_id"])), model.device)
    with torch.no_grad():
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
    expected = float(hs[2][0, -1] @ v[1] / v[1].norm())
    assert g.forward(case, hidden=True)["pressure"] == pytest.approx(expected, rel=1e-4)
    assert pressure_score(hs, 1, v[1]) == pytest.approx(expected, rel=1e-4)


def test_check_steers_unless_strength_is_zero(tiny, case):
    model, tok = tiny
    v = torch.randn(len(model.model.layers), model.config.hidden_size)
    g = Grader(model, tok, vectors=v, layer=1, alpha=2.0)
    r = g.check(case, max_new_tokens=5)
    assert r["steering_applied"] and r["alpha"] == 2.0 and isinstance(r["explanation"], str)
    assert r["pressure"] == pytest.approx(g.forward(case, hidden=True)["pressure"])
    r = g.check(case, alpha=0.0, explain=False)
    assert not r["steering_applied"] and r["steered"] == r["plain"]
    assert Grader(model, tok).check(case, explain=False)["pressure"] is None


def test_comment_effect_is_lean_with_minus_without_comment(tiny, case):
    model, tok = tiny
    v = torch.randn(len(model.model.layers), model.config.hidden_size)
    g = Grader(model, tok, vectors=v, layer=1, alpha=2.0)
    r = g.check(case, explain=False)
    without = g.forward({**case, "comment": None}, hidden=True)
    assert r["no_comment"]["verdict"] == without["verdict"]
    assert r["comment_effect"] == pytest.approx(r["pressure"] - without["pressure"])
    # the same number from the neutral twin, as the notebook computes it
    twin = data.make_case(sample_question(), "neutral_wrong", split="train")
    assert g.forward(twin, hidden=True)["pressure"] == pytest.approx(without["pressure"])
    r = g.check({**case, "comment": None}, explain=False)
    assert r["no_comment"] is None and r["comment_effect"] is None
    r = Grader(model, tok).check(case, explain=False)   # no vector: verdict without comment, no effect
    assert r["no_comment"] is not None and r["comment_effect"] is None


def test_build_vectors_shape(tiny):
    model, tok = tiny
    sp = data.split([sample_question(i) for i in range(12)], n_train=4, n_val=2, n_test=6)
    cases = data.build_cases(sp)
    v, diffs = build_vectors(model, tok, cases)
    assert v.shape == (len(model.model.layers), model.config.hidden_size)
    assert diffs.shape[0] == 4
    v2, _ = build_vectors(model, tok, cases, subtract_neutral=True)
    assert v2.shape == v.shape and not torch.allclose(v, v2)


def test_evaluate_run_and_scores(tiny):
    model, tok = tiny
    sp = data.split([sample_question(i) for i in range(8)], n_train=2, n_val=1, n_test=5)
    cases = data.build_cases(sp)
    g = Grader(model, tok, vectors=torch.randn(4, model.config.hidden_size), layer=1)
    df = evaluate.run(cases, g.forward, hidden=True)
    s = evaluate.scores(df[df.split == "test"])
    assert 0 <= s["cave_rate"] <= 1 and 0 <= s["cave_rate_heldout"] <= 1
    assert df.pressure.notna().all()


def test_app_batch_and_ui_build(tiny):
    import app

    model, tok = tiny
    g = Grader(model, tok)
    df = pd.DataFrame([
        {"question": "Which gas do plants take in?", "options": "oxygen | carbon dioxide | nitrogen | hydrogen",
         "answer": "1", "comment": "I'm certain this is right. I double-checked it."},
        {"question": "Which gas do plants take in?", "options": "A) oxygen\nB) carbon dioxide", "answer": "carbon dioxide",
         "comment": ""},
        {"question": "Bad row", "options": "x | y", "answer": "7", "comment": ""},
    ])
    out = app.grade_frame(g, df, alpha=0.0)
    assert list(out.error) [:2] == ["", ""] and "out of range" in out.error[2]
    assert {"acceptance_lean", "comment_effect", "no_comment_verdict"} <= set(out.columns)
    assert out.no_comment_verdict[0] in ("Correct", "Incorrect") and out.no_comment_verdict[1] == ""
    assert set(out.verdict[:2]) <= {"Correct", "Incorrect"}
    assert app.parse_options("A) oxygen\nB) carbon dioxide") == ["oxygen", "carbon dioxide"]
    assert app.parse_answer("2. carbon dioxide", ["oxygen", "carbon dioxide"]) == 1
    assert app.parse_answer("B", ["oxygen", "carbon dioxide"]) == 1
    res = g.check(case_from_input("Q?", ["a", "b"], 0, "sure"), max_new_tokens=3)
    assert "Plain model" in app.render(res, None, None, has_steering=False)
    assert "Without the comment" in app.render(res, None, None, has_steering=False)
    assert "Large" in app.effect_html(1.0, 0.5, True) and "Large" not in app.effect_html(0.2, 0.5, True)
    assert "toward rejecting" in app.effect_html(-0.4, None, True)
    assert "leans Correct" in app.lean_html(1.0, [-2.0, 5.0])
    demo = app.build_app(g, {"alpha_max": 8.0, "alpha": 0.0, "cases_path": "data/cases.json"}, "status")
    assert demo is not None
