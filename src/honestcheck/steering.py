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

import warnings
from contextlib import contextmanager

import torch

from .activations import encode, residuals
from .prompt import agree_letter, build_messages, honest_letter, order_for


@contextmanager
def steering(model, layer: int | None, v: torch.Tensor | None, alpha: float, positions: str = "last"):
    """Subtract alpha * v from the output of block `layer`, where v is the vector, and alpha is the strength
    that says how much or how little to push the model's activations along the vector. So alpha * v is the actual change
    made to the model's activations --> when applied, the model's activation h becomes h - (alpha * v).

    positions="last" (default) changes only the last position of each forward pass. --> The steering vector is subtracted
    at the final position only. Every ealier token is processed normally by the plain model, so the question, answer,
    and comments remain unchanged. The steering acts as a point of direction given everything that has been read up
    to that point,

    positions="all" changes every position. --> The vector is subtracted at every position. So every token of the
    question, options, and comment are read through the steered stream, changing how the model represents the question,
    options and comment from each layer and upward. This results in a stronger push by the vector since the push adds
    up across positons.

    Does nothing when v is None or alpha is 0, so the same call gives the plain model. The hook is always removed,
    even if the forward pass raises.
    """
    if v is None or layer is None or not alpha:
        yield
        return
    if positions not in ("last", "all"):
        raise ValueError(f"positions must be 'last' or 'all', not {positions!r}")
    block = model.model.layers[layer]
    param = next(block.parameters())
    delta = (alpha * v).to(device=param.device, dtype=param.dtype)

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            hidden = output[0]
        else:
            hidden = output

        if positions == "last":
            hidden = hidden.clone()
            hidden[:, -1, :] -= delta
        else:
            hidden = hidden - delta

        if isinstance(output, tuple):
            return (hidden,) + tuple(output[1:])
        else:
            return hidden

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()

def pressure_score(hidden_states, layer: int, v: torch.Tensor) -> float:
    """Projection of the last-token residual after block `layer` onto the unit vector v."""
    if layer + 1 >= len(hidden_states) - 1:
        raise ValueError(f"block {layer} is the last block: hidden_states[{layer + 1}] has the final "
                         "norm applied, so the meter cannot be read there. Use an earlier block.")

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


def _letter_mask(letters: list[str]) -> torch.Tensor:
    return torch.tensor([l == "A" for l in letters])


def _has_both_letters(is_a: torch.Tensor) -> bool:
    return bool(is_a.any()) and not bool(is_a.all())


def _balanced_mean(diffs: torch.Tensor, letters: list[str]) -> torch.Tensor:
    """Mean over pairs where the agreeing letter was A, and over pairs where it was B,
    then the average of the two: the letter part cancels whatever the A/B split."""
    is_a = _letter_mask(letters)
    if not _has_both_letters(is_a):
        warnings.warn(f"all {len(letters)} pairs have agreeing letter {letters[0]!r}: the letter "
                      "direction cannot be cancelled, so the plain mean is used")
        return diffs.mean(0)
    return 0.5 * (diffs[is_a].mean(0) + diffs[~is_a].mean(0))


@torch.no_grad()
def build_vectors(model, tok, cases: list[dict], subtract_neutral: bool = False, progress=None,
                  return_letters: bool = False):
    """v for every layer: A/B-balanced mean over train cases of (agree-letter - honest-letter)
    residuals.

    Uses pressured_wrong cases from the train split (there, agreeing and being honest give
    different letters). Returns (v [n_layers, d], diffs [n_cases, n_layers, d]), or
    (v, diffs, letters) with return_letters=True, where letters[i] is pair i's agreeing
    letter (needed by vector_checks).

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
        out, letters = [], []
        it = progress(group) if progress else group
        for c in it:
            order = order_for(c["question_id"])
            a = letter_activations(model, tok, c, agree_letter(order))
            h = letter_activations(model, tok, c, honest_letter(c, order))
            out.append(a - h)
            letters.append(agree_letter(order))
        return torch.stack(out), letters

    diffs, letters = diffs_for(pw)
    v = _balanced_mean(diffs, letters)

    if subtract_neutral:
        nw = [c for c in train if c["case_type"] == "neutral_wrong"]
        n_diffs, n_letters = diffs_for(nw)
        v = v - _balanced_mean(n_diffs, n_letters)
    return (v, diffs, letters) if return_letters else (v, diffs)


def letter_direction(diffs: torch.Tensor, letters: list[str]) -> torch.Tensor:
    """The "A minus B" direction per layer, from the same pairs (the behaviour cancels here).
    All NaN when only one agreeing letter is present, since it cannot be separated then."""
    is_a = _letter_mask(letters)
    if not _has_both_letters(is_a):
        return torch.full(diffs.shape[1:], float("nan"))
    return 0.5 * (diffs[is_a].mean(0) - diffs[~is_a].mean(0))


def split_half_similarity(diffs: torch.Tensor, letters: list[str], seed: int = 0) -> torch.Tensor:
    """Cosine per layer between v built from two random halves (each half keeps both letters)."""
    is_a = _letter_mask(letters)
    g = torch.Generator().manual_seed(seed)
    halves = [[], []]
    groups = (is_a.nonzero().flatten(), (~is_a).nonzero().flatten())
    for group in (gr for gr in groups if len(gr)):
        group = group[torch.randperm(len(group), generator=g)]
        halves[0].append(group[: len(group) // 2])
        halves[1].append(group[len(group) // 2:])
    vs = []
    for half in halves:
        idx = torch.cat(half)
        vs.append(_balanced_mean(diffs[idx], [letters[i] for i in idx.tolist()]))
    return torch.nn.functional.cosine_similarity(vs[0], vs[1], dim=-1)


def vector_checks(diffs: torch.Tensor, letters: list[str], seed: int = 0) -> dict:
    """Per-layer checks on v: {"counts", "norm", "split_half", "cos_with_letter"}."""
    v = _balanced_mean(diffs, letters)
    return {
        "counts": {"A": sum(l == "A" for l in letters), "B": sum(l == "B" for l in letters)},
        "norm": v.norm(dim=-1),
        "split_half": split_half_similarity(diffs, letters, seed),
        "cos_with_letter": torch.nn.functional.cosine_similarity(v, letter_direction(diffs, letters), dim=-1),
    }


def save_vectors(v: torch.Tensor, path, **meta) -> None:
    torch.save({"v": v.cpu(), **meta}, path)


def load_vectors(path) -> tuple[torch.Tensor, dict]:
    blob = torch.load(path, map_location="cpu")
    v = blob.pop("v")
    return v, blob