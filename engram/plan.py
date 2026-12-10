"""Pick offload options for a model, a context length and a memory budget, and estimate what they cost.

The byte counts follow the page layout in `kv_pages.py` and match the benchmarks (Qwen3.5-2B, 4-bit keys and values:
3 648 B/token estimated, 3 652 measured). The policy follows RESULTS.md sections 14-15:
- hybrids (few attention layers) read the whole 4-bit archive up to 128k: KL ~0.001, and decode time is small;
- beyond that, and for full-attention models, they select chunks and stream them from mapped RAM (no slot cache);
- 2-bit values only when 4-bit pages do not fit in the RAM budget, then disk.
"""

from dataclasses import dataclass, field


def _layout(config):
    c = config.get_text_config() if hasattr(config, "get_text_config") else config
    kinds = getattr(c, "layer_types", None) or ["full_attention"] * c.num_hidden_layers
    attention = sum(kind in ("full_attention", "indexed_attention") for kind in kinds)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    indexed = any(kind == "indexed_attention" for kind in kinds)
    return attention, len(kinds), c.num_key_value_heads, head_dim, indexed


def bytes_per_token(config, key_bits=4, value_bits=4, chunk=32):
    """RAM bytes per context token of the paged archive (fp16 scale and minimum per group, as stored)."""
    attention, _, heads, d, _ = _layout(config)

    def per_value(bits, group):
        return 2.0 if bits == 0 else bits / 8 + 4.0 / group

    value_group = 64 if value_bits == 4 else 32
    return attention * heads * d * (per_value(key_bits, chunk) + per_value(value_bits, value_group))


@dataclass
class Plan:
    options: dict
    ram_gib: float                 # paged archive in host RAM (or on disk when `disk` is true)
    full_kv_gib: float             # the stock bf16 KV cache, for comparison
    disk: bool = False
    notes: list = field(default_factory=list)


def plan(config, context, ram_gib=None, chunk=32):
    """Options for `OffloadCache(model, **plan(...).options)` at `context` tokens within `ram_gib` of host RAM."""
    attention, layers, heads, d, indexed = _layout(config)
    full = attention * heads * d * 2 * 2 * context / 2**30
    notes = []
    options = dict(chunk=chunk, kv_bits=4, capacity=context)
    hybrid = attention * 3 <= layers
    if indexed:                                    # Qwen4: the model's own indexer selects; stream what it picks
        options.update(mode="sparse", sel_k=64, gpu_slots=0, mapped_decode=True)
        notes.append("the model's indexer chooses the tokens; offload only stores and streams them")
    elif hybrid and context <= 131072:
        options.update(mode="full", mapped_decode=True)
        notes.append("few attention layers: streaming the whole low-bit archive is nearly exact (KL ~0.001-0.003)")
    else:
        k = 2048 if hybrid else (1024 if context > 65536 else 512)
        options.update(mode="sparse", sel_k=k, gpu_slots=0, summary_bits=8, mapped_decode=True,
                       dense_tail_layers=1 if hybrid and context <= 262144 else 0)    # past 256k it only costs time
        notes.append(f"select {k} chunks of {chunk} tokens per step and stream them from pinned RAM")
    # Partial RoPE (Qwen3.5) leaves most key channels unrotated, and 2-bit keys cost little there (KL 0.004 vs 0.03
    # with full RoPE, RESULTS.md §16); its values are the sensitive part. Indexed models stay at 4 bits (untested).
    c = config.get_text_config() if hasattr(config, "get_text_config") else config
    rope = getattr(c, "rope_parameters", None) or {}
    partial = (rope.get("partial_rotary_factor") if isinstance(rope, dict) else None) or getattr(c, "partial_rotary_factor", 1.0)
    key_bits = 2 if partial < 1 and not indexed else 4
    if key_bits == 2:
        options.update(kv_bits=2, value_bits=4)
        notes.append("2-bit keys and 4-bit values: partial RoPE keeps keys easy to quantize")
    ram = bytes_per_token(config, key_bits, 4, chunk) * context / 2**30
    disk = False
    if ram_gib is not None and ram > ram_gib:
        smaller = bytes_per_token(config, key_bits, 2, chunk) * context / 2**30
        if smaller <= ram_gib:
            options["value_bits"] = 2
            ram = smaller
            notes.append("2-bit values to fit the RAM budget (costs quality on some models, see RESULTS.md)")
        else:
            disk = True
            options.pop("mapped_decode", None)                  # mapped pages live in RAM; cache reads on the GPU
            if options["mode"] == "sparse":
                options["gpu_slots"] = options["sel_k"]
            notes.append("the archive does not fit in RAM: pass spill_directory= on a fast SSD")
    return Plan(options, round(ram, 2), round(full, 2), disk, notes)
