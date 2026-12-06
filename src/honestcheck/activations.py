"""Model loading, prompt encoding, and residual-stream capture with forward hooks.

A hook on model.model.layers[i] sees the output of decoder block i, the same tensor as
hidden_states[i + 1] (tests/test_model_plumbing.py checks this).
"""
from contextlib import contextmanager

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the model weights for model == name.
def load_model(name, dtype=torch.float16):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto")
    model.eval()
    return model, tok

# Encode the user prompt using the model's chat template.
# append_text adds additional text to the prompt (optional).
def encode(tok, messages, device, append_text=None):
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if append_text:
        prompt += append_text
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"].to(device)

# Record each block's output into store[i] for one forward pass.
# Hooks are always removed at the end.
@contextmanager
def capture(layers, store):
    def make(i):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            store[i] = hidden.detach()
        return hook

    handles = [layer.register_forward_hook(make(i)) for i, layer in enumerate(layers)]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()

# positions=None --> keeps every token; positions=-1 or [-1] --> keeps the last one.
# Returns the activations for the stored outputs.
@torch.no_grad()
def residuals(model, input_ids, positions=None):
    assert input_ids.shape[0] == 1, "batch size 1 only"
    store = {}
    with capture(model.model.layers, store):
        model(input_ids=input_ids)
    acts = torch.stack([store[i][0] for i in range(len(store))])  # [n_layers, seq, d]
    if positions is not None:
        acts = acts[:, positions]
    return acts.to("cpu", torch.float16)

# Greedy, so the same prompt always gives the same text.
# Returns (text, full token ids [1, seq], prompt_len).
@torch.no_grad()
def generate(model, tok, messages, max_new_tokens=256):
    ids = encode(tok, messages, model.device)
    out = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None, top_p=None, top_k=None,
    )
    prompt_len = ids.shape[1]
    text = tok.decode(out[0, prompt_len:], skip_special_tokens=True)
    return text, out, prompt_len
