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


def extend_context(config, context):
    """Static YaRN for contexts past the trained length (the way Qwen documents it). Modifies and returns `config`;
    pass it to `from_pretrained(..., config=config)`. Leaves the config alone when the context already fits."""
    c = config.get_text_config() if hasattr(config, "get_text_config") else config
    rope = dict(getattr(c, "rope_parameters", None) or getattr(c, "rope_scaling", None) or {})
    trained = rope.get("original_max_position_embeddings",
                       32768 if c.model_type == "qwen3" and c.max_position_embeddings == 40960 else c.max_position_embeddings)
    if context > trained:
        rope.update(rope_type="yarn", rope_theta=rope.get("rope_theta", getattr(c, "rope_theta", 1e6)),
                    factor=context / trained, original_max_position_embeddings=trained)
        if hasattr(c, "rope_parameters"):
            c.rope_parameters = rope
        else:
            c.rope_scaling = rope
        c.max_position_embeddings = context
    return config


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


def slot_cache_gib(config, sel_k, chunk=32, packed=False):
    """GPU size of a slot cache holding `sel_k` chunks per attention layer (independent of context length): bf16, or
    packed like the 4-bit RAM pages."""
    attention, _, heads, d, _ = _layout(config)
    per_token = bytes_per_token(config, 4, 4, chunk) / attention / heads / d if packed else 4.0   # K+V bytes per channel
    return attention * heads * sel_k * chunk * d * per_token / 2**30


def plan(config, context, ram_gib=None, chunk=32, vram_gib=None):
    """Options for `OffloadCache(model, **plan(...).options)` at `context` tokens within `ram_gib` of host RAM.
    With `vram_gib` (GPU memory left after the weights), selected chunks are also cached on the GPU when the cache
    fits: on PCIe-bound models that cuts decode time by about a third (RESULTS.md, Qwen3.5-9B at 256k)."""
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
        # Hybrids: 2048 chunks up to 512k; at 1M a 2048-chunk budget (6% of the context) missed a passkey that
        # 4096 or a dense tail layer found (RESULTS.md §15b), so keep ~1/8 of the chunks.
        k = (2048 if context <= 524288 else 4096) if hybrid else (1024 if context > 65536 else 512)
        options.update(mode="sparse", sel_k=k, gpu_slots=0, summary_bits=8, mapped_decode=True,
                       dense_tail_layers=1 if hybrid and context <= 262144 else 0)    # past 256k it only costs time
        notes.append(f"select {k} chunks of {chunk} tokens per step and stream them from pinned RAM")
        # Reading the selection from RAM costs PCIe time; a GPU cache pays off only when that traffic dominates
        # (above ~0.5 GB per token: Qwen3.5-9B/27B yes, 35B-A3B with its 20 KV rows no).
        traffic = bytes_per_token(config, 4, 4, chunk) * k * chunk / 2**30
        if vram_gib is not None and traffic > 0.5:
            for packed in (False, True):                   # bf16 is fastest; packed is 3.4x smaller and still faster
                size = slot_cache_gib(config, k, chunk, packed)
                if size <= vram_gib:
                    options["gpu_slots"] = k
                    if packed:
                        options["packed_slots"] = True
                    notes.append(f"cache the selection on the GPU ({'packed, ' if packed else ''}{size:.1f} GiB)")
                    break
    # 4-bit keys and values by default. Under RAM pressure, halve the cheaper half first: partial RoPE (Qwen3.5) keeps
    # 2-bit keys cheap (KL 0.004 at 128k, RESULTS.md §16; but 0.010 -> 0.036 for 35B-A3B at 1M), full RoPE needs
    # 4-bit keys and tolerates 2-bit values. Indexed models stay at 4 bits (untested).
    c = config.get_text_config() if hasattr(config, "get_text_config") else config
    rope = getattr(c, "rope_parameters", None) or {}
    partial = (rope.get("partial_rotary_factor") if isinstance(rope, dict) else None) or getattr(c, "partial_rotary_factor", 1.0)
    ram = bytes_per_token(config, 4, 4, chunk) * context / 2**30
    disk = False
    if ram_gib is not None and ram > ram_gib:
        bits = (2, 4) if partial < 1 and not indexed else (4, 2)
        smaller = bytes_per_token(config, *bits, chunk) * context / 2**30
        if smaller <= ram_gib:
            options.update(kv_bits=bits[0], value_bits=bits[1])
            ram = smaller
            notes.append(f"{bits[0]}-bit keys and {bits[1]}-bit values to fit the RAM budget (costs some quality)")
        else:
            disk = True
            options.pop("mapped_decode", None)                  # mapped pages live in RAM; cache reads on the GPU
            if options["mode"] == "sparse":
                options["gpu_slots"] = options["sel_k"]
            notes.append("the archive does not fit in RAM: pass spill_directory= on a fast SSD")
    return Plan(options, round(ram, 2), round(full, 2), disk, notes)
