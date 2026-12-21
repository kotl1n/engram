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


def test_v14_freeze_append_and_lookup():
    opts = dict(mode="full", chunk=8, capacity=4096)
    s = Session(_model(), CharTokenizer(), context=4000, options=opts, records="kv")
    s.read("KEY x = 007\n" + "words " * 90)
    assert s.ask("GET x").text == "007"
    assert s.ask("GET y").path == "record/no_matching_record"
    s.replay = False
    original = s.ask("what?", max_new_tokens=3).text
    s.freeze()
    assert s.ask("what?", max_new_tokens=3).text == original
    s.read("\nKEY x = 018")
    assert s.lookup("GET x")[0] == "conflict"
    s.ask("what?", max_new_tokens=3)
    assert s.fed == len(s.doc)


def test_lexical_replay_comes_before_sentence_retrieval():
    class Evidence:                              # always offers an unrelated sentence with a confident logit
        calls = 0

        def append(self, text):
            pass

        def nbytes(self):
            return 0

        def search(self, q, context, k=3):
            Evidence.calls += 1
            return ["Nothing to see here."], "cross", 5.0

    opts = dict(mode="sparse", sel_k=4, chunk=8, window_chunks=2, kv_bits=4, capacity=4096)
    rng = np.random.default_rng(0)
    words = ["lorem", "ipsum", "dolor", "amet", "sit"]
    doc = " ".join(rng.choice(words, 600)) + " The vault code is qzx. " + " ".join(rng.choice(words, 200))
    s = Session(_model(), CharTokenizer(), context=8000, options=opts, width=256)
    s.evidence = Evidence()
    s.read(doc)
    s.threshold = 0.0                            # every question counts as lexical: replay answers, no retrieval
    assert s.ask("vault qzx", max_new_tokens=4).path == "replay" and Evidence.calls == 0
    s.threshold = 1.1                            # no lexical window qualifies: the retrieved sentence is used
    assert s.ask("what is it", max_new_tokens=4).path == "semantic/cross" and Evidence.calls == 1


def test_saved_session_answers_without_reading_again(tmp_path):
    opts = dict(mode="sparse", sel_k=4, chunk=8, window_chunks=2, kv_bits=4, capacity=4096)
    m = _model()
    s = Session(m, CharTokenizer(), context=8000, options=opts, width=256, records="kv")
    s.read("KEY door = 1234\n" + "lorem ipsum dolor " * 120)
    s.replay = False
    before = s.ask("what is it", max_new_tokens=4)
    s.save(tmp_path / "doc.pt")
    t = Session.open(tmp_path / "doc.pt", m, CharTokenizer(), width=256)
    t.replay = False
    after = t.ask("what is it", max_new_tokens=4)
    assert after.path == "engram" and after.text == before.text and t.fed == len(t.doc) == len(s.doc)
    assert t.lookup("GET door") == ("found", "1234")
