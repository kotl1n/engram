import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from engram.session import Session


class CharTokenizer:
    """ids = byte values + 2; no chat template, so the session uses the plain-text format."""
    unk_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [b + 2 for b in text.encode()][:]

    def decode(self, ids, skip_special_tokens=True):
        return bytes(max(0, i - 2) % 256 for i in ids).decode(errors="replace")

    def apply_chat_template(self, *a, **k):
        raise ValueError("no template")

    def convert_tokens_to_ids(self, t):
        return 0


def _model():
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    c = Qwen3_5TextConfig(vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
                          linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                          layer_types=["linear_attention", "full_attention"] * 2, max_position_embeddings=8192)
    m = Qwen3_5ForCausalLM(c).eval()
    m.generation_config.eos_token_id = 1
    return m


def test_session_answers_through_both_paths_and_keeps_the_cache():
    m = _model()
    opts = dict(mode="sparse", sel_k=4, chunk=8, window_chunks=2, kv_bits=4, capacity=4096)
    rng = np.random.default_rng(0)
    words = ["lorem", "ipsum", "dolor", "amet", "sit"]
    doc = " ".join(rng.choice(words, 600)) + " The vault code is qzx. " + " ".join(rng.choice(words, 200))
    s = Session(m, CharTokenizer(), context=8000, options=opts, width=256)
    s.read(doc)
    lexical = s.ask("vault qzx", max_new_tokens=4)          # rare words of the question sit in one window
    assert lexical.coverage >= 0.4
    s.replay = False
    a = s.ask("what is it", max_new_tokens=4)
    b = s.ask("what is it", max_new_tokens=4)
    assert a.path == b.path == "engram" and a.text == b.text   # restored to the document state between questions
    s.read(" more text")
    assert s.ask("what is it", max_new_tokens=4).path == "engram" and s.fed == len(s.doc)
