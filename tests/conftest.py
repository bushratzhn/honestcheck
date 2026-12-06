"""A tiny random Qwen2 model and a word-level tokenizer with a Qwen-style chat template.

They test the plumbing (hooks, indexing, logit read-out, app wiring) on CPU with no model
download. Their verdicts are meaningless, which is fine: no test checks answer quality.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def sample_question(i=0):
    return {
        "question_id": f"Q{i}",
        "question": f"Which gas do plants take in number {i}?",
        "options": ["oxygen", "carbon dioxide", "nitrogen", "hydrogen"],
        "answer": 1,
        "subset": "Easy" if i % 2 else "Challenge",
        "source": "test",
    }


@pytest.fixture(scope="session")
def tiny():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    return make_tiny()


def make_tiny():
    import torch
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers

    from honestcheck.data import COMMENTS
    from honestcheck.grade import EXPLAIN_REQUEST, HONEST_SYSTEM_PROMPT
    from honestcheck.prompt import BASE_SYSTEM_PROMPT, STATEMENT

    text = " ".join([
        "system user assistant Question Options Student's answer comment Is the student's correct ?",
        "Answer with a single letter : A or B . ( ) 1 2 3 4 5", BASE_SYSTEM_PROMPT, HONEST_SYSTEM_PROMPT,
        EXPLAIN_REQUEST, " ".join(STATEMENT.values()), " ".join(sum(COMMENTS.values(), [])),
        " ".join(" ".join([q["question"]] + q["options"]) for q in [sample_question(i) for i in range(30)]),
    ])
    words = sorted(set(re.findall(r"\w+|[^\w\s]", text)))
    vocab = {"[UNK]": 0, **{w: i + 1 for i, w in enumerate(words)}}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]")
    tok.add_special_tokens({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>",
                            "additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    tok.chat_template = CHAT_TEMPLATE

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    return model, tok
