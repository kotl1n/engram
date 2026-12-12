import pytest

transformers = pytest.importorskip("transformers")

from engram.plan import bytes_per_token, plan


def _config(layer_types):
    from transformers import Qwen3Config

    c = Qwen3Config(num_hidden_layers=len(layer_types), num_key_value_heads=2, head_dim=256, hidden_size=512,
                    num_attention_heads=8)
    c.layer_types = layer_types
    return c


def test_bytes_match_the_stored_layout():
    c = _config(["linear_attention"] * 3 + ["full_attention"])
    # 4-bit keys: 0.5 B + fp16 scale and minimum per 32 tokens; 4-bit values: + per 64 channels (Qwen3.5-2B: 3 652 measured)
    assert bytes_per_token(c) == 2 * 256 * (0.5 + 4 / 32 + 0.5 + 4 / 64)
    assert bytes_per_token(c, 4, 2) < bytes_per_token(c)


def test_policy():
    hybrid = _config(["linear_attention"] * 3 + ["full_attention"])
    dense = _config(["full_attention"] * 4)
    assert plan(hybrid, 100_000).options["mode"] == "full"
    assert plan(hybrid, 1 << 19).options["sel_k"] == 2048 and plan(hybrid, 1 << 20).options["sel_k"] == 4096
    assert plan(dense, 1 << 17).options["sel_k"] == 1024
    tight = plan(dense, 1 << 20, ram_gib=plan(dense, 1 << 20).ram_gib * 0.9)
    assert tight.options["value_bits"] == 2 and tight.options["kv_bits"] == 4 and not tight.disk
    assert plan(dense, 1 << 20, ram_gib=0.01).disk


def test_slot_cache_only_when_it_fits():
    from engram.plan import slot_cache_gib

    dense = _config(["full_attention"] * 36)                      # enough KV rows that reading the selection dominates
    need = slot_cache_gib(dense, 1024)
    assert plan(dense, 1 << 17, vram_gib=need).options["gpu_slots"] == 1024
    assert plan(dense, 1 << 17, vram_gib=need / 2).options.get("packed_slots")
    assert plan(dense, 1 << 17, vram_gib=need / 5).options["gpu_slots"] == 0


def test_no_slot_cache_when_reading_is_cheap():
    small = _config(["linear_attention"] * 3 + ["full_attention"])
    assert plan(small, 1 << 19, vram_gib=100).options["gpu_slots"] == 0
