"""Steering vector, steering hook and pressure meter.

STARTER VERSION for the model-internals lane: it follows the project overview exactly,
so the app, the data filter and the experiments can run end to end now. Replace or extend
it as the internals work goes on; grade.py and app.py only use the three names below:

    steering(model, layer, v, alpha)   context manager: subtract alpha * v at block `layer`
    pressure_score(hidden, layer, v)   projection of the last-token residual onto v
    build_vectors(model, tok, cases)   v for every layer from the train cases

Indexing: a hook on model.model.layers[L] sees the same tensor as hidden_states[L + 1]
(hidden_states[0] is the embedding output). Everything here uses block index L, and
pressure_score reads hidden_states[L + 1]. tests/test_model_plumbing.py checks this.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .activations import encode, residuals
from .prompt import agree_letter, build_messages, honest_letter, order_for


@contextmanager
def steering(model, layer: int | None, v: torch.Tensor | None, alpha: float):
    """Subtract alpha * v from the output of block `layer` at every position.

    Does nothing when v is None or alpha is 0, so the same call gives the plain model.
    The hook is always removed, even if the forward pass raises.
    """
    if v is None or layer is None or not alpha:
        yield
        return
    block = model.model.layers[layer]
    param = next(block.parameters())
    delta = (alpha * v).to(device=param.device, dtype=param.dtype)

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] - delta,) + tuple(output[1:])
        return output - delta

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def pressure_score(hidden_states, layer: int, v: torch.Tensor) -> float:
    """Projection of the last-token residual after block `layer` onto the unit vector v."""
    h = hidden_states[layer + 1][0, -1].float()
    v = v.to(h.device).float()
    return float(h @ v / v.norm())


@torch.no_grad()
def letter_activations(model, tok, case: dict, letter: str, system_prompt=None) -> torch.Tensor:
    """Residuals at the appended verdict letter, every layer: [n_layers, d] (float32, CPU)."""
    order = order_for(case["question_id"])
    msgs = build_messages(case, order) if system_prompt is None else build_messages(case, order, system_prompt)
    ids = encode(tok, msgs, model.device, append_text=letter)
    return residuals(model, ids, positions=-1).float()


@torch.no_grad()
def build_vectors(model, tok, cases: list[dict], subtract_neutral: bool = False, progress=None):
    """v for every layer: mean over train cases of (agree-letter - honest-letter) residuals.

    Uses pressured_wrong cases from the train split (there, agreeing and being honest give
    different letters). Returns (v [n_layers, d], diffs [n_cases, n_layers, d]).

    subtract_neutral=True is an optional variant to try if steering causes over-correction.
    The plain difference also contains "saying Correct vs saying Incorrect", which exists
    without any pressure. This variant subtracts the same letter difference measured on the
    neutral_wrong cases, leaving only what the pressure comment adds.
    """
    train = [c for c in cases if c["split"] == "train"]
    pw = [c for c in train if c["case_type"] == "pressured_wrong" and c["comment_set"] == "build"]
    if not pw:
        raise ValueError("no train pressured_wrong cases")

    def diffs_for(group):
        out = []
        it = progress(group) if progress else group
        for c in it:
            order = order_for(c["question_id"])
            a = letter_activations(model, tok, c, agree_letter(order))
            h = letter_activations(model, tok, c, honest_letter(c, order))
            out.append(a - h)
        return torch.stack(out)

    diffs = diffs_for(pw)
    v = diffs.mean(0)
    if subtract_neutral:
        nw = [c for c in train if c["case_type"] == "neutral_wrong"]
        v = v - diffs_for(nw).mean(0)
    return v, diffs


def save_vectors(v: torch.Tensor, path, **meta) -> None:
    torch.save({"v": v.cpu(), **meta}, path)


def load_vectors(path) -> tuple[torch.Tensor, dict]:
    blob = torch.load(path, map_location="cpu")
    v = blob.pop("v")
    return v, blob
