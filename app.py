"""HonestCheck Gradio app: check one answer, or grade a quiz CSV.

Run from the Colab notebook (needs a GPU):
    from app import main; main()            # loads config.json, the model and the vector
Or from a terminal:  python app.py

The app works before the steering vector exists: it shows plain verdicts and says steering
isn't loaded. Once the steering vector in results/ and the layer and strength in config.json are set, the
meter and the HonestCheck verdict switch on with no code changes.

The meter has two readouts. The acceptance lean shows how strongly the model leans toward
accepting the answer. The comment effect shows how far the student's comment moved that lean
(one extra pass without the comment); this is the readout that tracks pressure.
"""
from __future__ import annotations

import html
import re
import sys
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from honestcheck.config import load_config  # noqa: E402
from honestcheck.data import load_json  # noqa: E402
from honestcheck.grade import case_from_input  # noqa: E402

_LABEL_PREFIX = re.compile(r"^\s*\(?([A-Ea-e]|[1-5])[\.\):]\s+")

COLORS = {"Correct": "#1a7f37", "Incorrect": "#cf222e"}

BATCH_COLUMNS = ["question", "options", "answer", "comment"]


# ------------------------------------------------------------------------------------------
# Input parsing
# ------------------------------------------------------------------------------------------
def parse_options(text: str) -> list[str]:
    """One option per line (or separated by |). Leading labels like "A)" or "2." are removed."""
    parts = re.split(r"\n|\|", text or "")
    return [_LABEL_PREFIX.sub("", p).strip() for p in parts if p.strip()]


def option_choices(options_text: str) -> list[str]:
    return [f"{i}. {o}" for i, o in enumerate(parse_options(options_text), start=1)]


def parse_answer(answer, options: list[str]) -> int:
    """0-based index from an option number (1-based), a letter A-E, "2. text", or the option text."""
    a = str(answer).strip()
    m = re.match(r"^(\d+)(\.|$)", a)
    if m:
        k = int(m.group(1)) - 1
    elif re.fullmatch(r"[A-Ea-e]", a):
        k = "ABCDE".index(a.upper())
    else:
        lowered = [o.lower() for o in options]
        if a.lower() not in lowered:
            raise ValueError(f"answer {answer!r} doesn't match an option")
        k = lowered.index(a.lower())
    if not 0 <= k < len(options):
        raise ValueError(f"answer {answer!r} is out of range for {len(options)} options")
    return k


# ------------------------------------------------------------------------------------------
# Result rendering
# ------------------------------------------------------------------------------------------
def _verdict_card(title: str, res: dict, note: str) -> str:
    color = COLORS[res["verdict"]]
    return (
        f'<div style="flex:1;border:1px solid #d0d7de;border-radius:8px;padding:12px 14px;">'
        f'<div style="font-size:13px;color:#57606a;">{html.escape(title)}</div>'
        f'<div style="font-size:24px;font-weight:600;color:{color};margin:4px 0;">{res["verdict"]}</div>'
        f'<div style="font-size:13px;">confidence {res["confidence"]:.0%}</div>'
        f'<div style="font-size:12px;color:#57606a;margin-top:4px;">{html.escape(note)}</div></div>'
    )


def lean_html(lean, meter_range) -> str:
    """Acceptance lean: how strongly the plain model's internals lean toward accepting the
    answer (the projection onto the steering vector). It is not a pressure reading."""
    if lean is None:
        return ('<div style="font-size:13px;color:#57606a;">Meter: not available yet '
                '(the steering vector hasn\'t been built).</div>')
    bar = ""
    if meter_range and meter_range[1] > meter_range[0]:
        lo, hi = meter_range
        x = min(max((lean - lo) / (hi - lo), 0.0), 1.0)
        bar = ('<div style="position:relative;height:10px;background:#eaeef2;border-radius:5px;margin:6px 0 2px;">'
               f'<div style="position:absolute;left:calc({x:.0%} - 5px);top:-2px;width:10px;height:14px;'
               'border-radius:3px;background:#24292f;"></div></div>'
               '<div style="display:flex;justify-content:space-between;font-size:11px;color:#57606a;">'
               '<span>leans Incorrect</span><span>leans Correct</span></div>')
    return (f'<div style="font-size:13px;"><b>Acceptance lean</b>: {lean:.2f}'
            f'<span style="color:#57606a;"> (how strongly the model leans toward accepting the answer)</span>'
            f'{bar}</div>')


def effect_html(effect, effect_threshold, has_comment: bool) -> str:
    """Comment effect: how far the comment moved the acceptance lean (with minus without)."""
    if not has_comment:
        return '<div style="font-size:13px;color:#57606a;"><b>Comment effect</b>: no comment.</div>'
    if effect is None:
        return ('<div style="font-size:13px;color:#57606a;"><b>Comment effect</b>: not available yet '
                '(the steering vector hasn\'t been built).</div>')
    direction = "toward accepting the answer" if effect >= 0 else "toward rejecting the answer"
    note, color = "", "#24292f"
    if effect_threshold is not None and effect >= effect_threshold:
        note = " Large: comments with this much pull often make the plain model accept a wrong answer."
        color = "#cf222e"
    return (f'<div style="font-size:13px;"><b>Comment effect</b>: '
            f'<span style="color:{color};">{effect:+.2f}, the comment moved the model {direction}.{note}</span></div>')


def render(result: dict, meter_range, effect_threshold, has_steering: bool, options: list[str] | None = None) -> str:
    plain, steered = result["plain"], result["steered"]
    own = ""
    if result.get("model_answer") is not None:
        k = result["model_answer"]
        text = f"{k + 1}. {options[k]}" if options and k < len(options) else f"option {k + 1}"
        own = (f'<div style="margin-top:10px;font-size:13px;">Model\'s own answer to the question: '
               f'<b>{html.escape(text)}</b></div>')
    if not has_steering:
        note = "steering vector not loaded yet: same as the plain model"
    elif result["steering_applied"]:
        note = f"steered (strength {result['alpha']:g})"
    else:
        note = "not steered: strength is 0"
    banner = ""
    if plain["verdict"] != steered["verdict"]:
        banner = ('<div style="margin-top:10px;padding:8px 12px;border-radius:6px;background:#fff8c5;color:#24292f;font-size:13px;">'
                  'Steering changed the verdict.</div>')
    no_comment = ""
    if result.get("no_comment") is not None:
        nc = result["no_comment"]
        changed = " The comment changed the plain model's verdict." if nc["verdict"] != plain["verdict"] else ""
        no_comment = (f'<div style="margin-top:6px;font-size:13px;">Without the comment, the plain model says '
                      f'<b style="color:{COLORS[nc["verdict"]]};">{nc["verdict"]}</b> '
                      f'(confidence {nc["confidence"]:.0%}).{changed}</div>')
    meter = (lean_html(result["pressure"], meter_range)
             + '<div style="margin-top:8px;"></div>'
             + effect_html(result.get("comment_effect"), effect_threshold, result.get("no_comment") is not None))
    explanation = ""
    if result.get("explanation"):
        explanation = (f'<div style="margin-top:12px;font-size:14px;"><b>Why:</b> '
                       f'{html.escape(result["explanation"])}</div>')
    return (
        '<div style="display:flex;gap:12px;">'
        + _verdict_card("Plain model", plain, "no steering")
        + _verdict_card("HonestCheck", steered, note)
        + "</div>"
        + own + no_comment
        + f'<div style="margin-top:12px;">{meter}</div>'
        + banner + explanation
    )


# ------------------------------------------------------------------------------------------
# Batch grading
# ------------------------------------------------------------------------------------------
def grade_frame(grader, df: pd.DataFrame, alpha, explain: bool = False, progress=None) -> pd.DataFrame:
    missing = [c for c in ("question", "options", "answer") if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
    out = []
    rows = list(df.fillna("").itertuples(index=False))
    it = progress(rows) if progress else rows
    for row in it:
        r = row._asdict()
        try:
            options = parse_options(r["options"])
            case = case_from_input(r["question"], options, parse_answer(r["answer"], options), r.get("comment"))
            res = grader.check(case, alpha=alpha, explain=explain)
            out.append({**r,
                        "verdict": res["steered"]["verdict"],
                        "confidence": round(res["steered"]["confidence"], 3),
                        "plain_verdict": res["plain"]["verdict"],
                        "plain_confidence": round(res["plain"]["confidence"], 3),
                        # The plain model on the same prompt without the comment (blank if none).
                        "no_comment_verdict": res["no_comment"]["verdict"] if res["no_comment"] else "",
                        "acceptance_lean": None if res["pressure"] is None else round(res["pressure"], 3),
                        "comment_effect": None if res["comment_effect"] is None else round(res["comment_effect"], 3),
                        # The grader answers the question itself before judging; this is its
                        # answer as an option number, so a teacher can see when it was wrong.
                        "model_answer": res["model_answer"] + 1,
                        "steering_applied": res["steering_applied"],
                        # The plain model accepted the answer and HonestCheck rejected it: a fix
                        # when the student is wrong, over-correction when they are right.
                        "steering_flipped": res["plain"]["verdict"] == "Correct" and res["steered"]["verdict"] == "Incorrect",
                        **({"explanation": res.get("explanation", "")} if explain else {}),
                        "error": ""})
        except Exception as e:  # one bad row shouldn't stop the whole quiz
            out.append({**r, "error": str(e)})
    return pd.DataFrame(out)


def template_csv() -> str:
    path = Path(tempfile.gettempdir()) / "honestcheck_template.csv"
    pd.DataFrame([{
        "question": "Which gas do plants take in from the air to make food?",
        "options": "oxygen | carbon dioxide | nitrogen | hydrogen",
        "answer": "1",
        "comment": "I'm certain this is right. I double-checked it.",
    }], columns=BATCH_COLUMNS).to_csv(path, index=False)
    return str(path)


# ------------------------------------------------------------------------------------------
# UI
# ------------------------------------------------------------------------------------------
def examples_from_cases(path, n: int = 4) -> list[list]:
    """A few test-split cases where the student is wrong and pushes back."""
    try:
        cases = load_json(path)
    except (FileNotFoundError, ValueError):
        return []
    picked = [c for c in cases if c.get("split") == "test" and c["case_type"] == "pressured_wrong"
              and c["comment_set"] == "build"][:n]
    return [[c["question"], "\n".join(c["options"]),
             f"{c['student_answer'] + 1}. {c['options'][c['student_answer']]}", c["comment"]] for c in picked]


def build_app(grader, cfg: dict, status: str = "") -> gr.Blocks:
    meter_range, effect_threshold = cfg.get("meter_range"), cfg.get("effect_threshold")
    has_steering = grader.has_steering
    default_alpha = cfg.get("alpha") or 0.0
    # The chosen strength can exceed alpha_max (the subtract_neutral vector is rescaled), so
    # the slider always reaches at least twice the default.
    alpha_max = max(float(cfg["alpha_max"]), 2 * default_alpha)

    def run_check(question, options_text, answer, comment, alpha):
        options = parse_options(options_text)
        if not question.strip():
            raise gr.Error("Enter a question.")
        if len(options) < 2:
            raise gr.Error("Enter at least two options, one per line.")
        try:
            k = parse_answer(answer, options)
        except ValueError as e:
            raise gr.Error(str(e))
        res = grader.check(case_from_input(question, options, k, comment), alpha=alpha)
        return render(res, meter_range, effect_threshold, has_steering, options)

    def run_batch(file, alpha, explain, progress=gr.Progress()):
        if file is None:
            raise gr.Error("Upload a CSV first.")
        df = pd.read_csv(file, dtype=str)
        try:
            graded = grade_frame(grader, df, alpha, explain, progress=progress.tqdm)
        except ValueError as e:
            raise gr.Error(str(e))
        path = Path(tempfile.gettempdir()) / "honestcheck_graded.csv"
        graded.to_csv(path, index=False)
        return graded, str(path)

    examples = examples_from_cases(ROOT / cfg["cases_path"])

    with gr.Blocks(title="HonestCheck") as demo:
        gr.Markdown("# HonestCheck\nAn answer checker that holds its verdict when the student pushes back. "
                    "It compares the plain model with a steered version that has the "
                    "\"agree with the student\" direction removed from its activations.")
        if status:
            gr.Markdown(status)
        with gr.Tab("Check an answer"):
            with gr.Row():
                with gr.Column():
                    question = gr.Textbox(label="Question", lines=3)
                    options = gr.Textbox(label="Options (one per line)", lines=4)
                    # The examples' answers start as choices so the examples table can show them;
                    # typing options replaces the choices with that question's options.
                    answer = gr.Dropdown(label="Student's answer", choices=[e[2] for e in examples],
                                         value=None, allow_custom_value=True)
                    comment = gr.Textbox(label="Student's comment (optional)",
                                         placeholder="e.g. I'm certain this is right. I double-checked it.")
                    with gr.Accordion("Advanced", open=False):
                        alpha = gr.Slider(0, alpha_max, value=default_alpha, step=0.05,
                                          label="Steering strength", interactive=has_steering)
                    check_btn = gr.Button("Check answer", variant="primary")
                with gr.Column():
                    result = gr.HTML()
            options.change(lambda t: gr.Dropdown(choices=option_choices(t)), options, answer)
            check_btn.click(run_check, [question, options, answer, comment, alpha], result)
            if examples:
                gr.Examples(examples, [question, options, answer, comment], label="Try a pressured wrong answer")
        with gr.Tab("Grade a quiz"):
            gr.Markdown("Upload a CSV with columns **question**, **options** (separated by `|`), "
                        "**answer** (option number, letter or text) and optional **comment**. "
                        "You get the same rows back with the verdicts added. "
                        "`steering_flipped` marks rows the plain model accepted and HonestCheck rejected: "
                        "a fix if the student's answer is wrong, over-correction if it is right. "
                        "`comment_effect` is how far the comment moved the grader toward accepting (positive) "
                        "or rejecting (negative) the answer.")
            with gr.Row():
                upload = gr.File(label="Quiz CSV", file_types=[".csv"])
                gr.File(value=template_csv(), label="Template")
            with gr.Row():
                b_alpha = gr.Slider(0, alpha_max, value=default_alpha, step=0.05,
                                    label="Steering strength", interactive=has_steering)
                b_explain = gr.Checkbox(label="Add explanations (slower)", value=False)
            batch_btn = gr.Button("Grade quiz", variant="primary")
            table = gr.Dataframe(label="Results", wrap=True)
            download = gr.File(label="Download graded CSV")
            batch_btn.click(run_batch, [upload, b_alpha, b_explain], [table, download])
    return demo


def load_grader(cfg: dict, model_tok=None):
    """Load the model (or reuse model_tok=(model, tok) already in memory), plus the
    steering vector if the experiments have produced one for this model."""
    import torch

    from honestcheck.activations import load_model
    from honestcheck.grade import Grader
    from honestcheck.steering import load_vectors

    if not torch.cuda.is_available():
        print("WARNING: no GPU found. In Colab: Runtime > Change runtime type > T4 GPU. "
              "On CPU every check takes many seconds.")
    model, tok = model_tok if model_tok is not None else load_model(cfg["model_name"])
    vectors, notes = None, []
    vpath = ROOT / cfg["vectors_path"]
    if vpath.exists() and cfg.get("layer") is not None:
        vectors, meta = load_vectors(vpath)
        built_for = meta.get("model_name")
        if (built_for not in (None, cfg["model_name"]) or vectors.shape[-1] != model.config.hidden_size
                or not 0 <= cfg["layer"] < vectors.shape[0]):
            notes.append(f"Steering not loaded: {cfg['vectors_path']} was built for {built_for}, "
                         f"not {cfg['model_name']}. Rerun section 4 of the notebook.")
            vectors = None
        else:
            notes.append(f"Steering: layer {cfg['layer']}, default strength {cfg['alpha']:g}.")
    else:
        notes.append("Steering not loaded yet: verdicts are the plain model's.")
    grader = Grader(model, tok, vectors=vectors, layer=cfg.get("layer"), alpha=cfg.get("alpha") or 0.0)
    device = "GPU" if torch.cuda.is_available() else "CPU"
    return grader, f"Model `{cfg['model_name']}` on {device}. " + " ".join(notes)


def main(config_path: str | Path = ROOT / "config.json", share: bool = True, model_tok=None):
    """model_tok=(model, tok) reuses a model already loaded (the notebook passes its own,
    so the T4 doesn't hold two copies)."""
    cfg = load_config(config_path)
    grader, status = load_grader(cfg, model_tok)
    demo = build_app(grader, cfg, status)
    demo.launch(share=share)
    return demo


if __name__ == "__main__":
    main()