"""
Генерация с кэшем K/V префикса в памяти CPU (pinned) для готовых моделей HF (Qwen3 и др.), B=1.

После префилла законченные чанки каждого слоя переезжают на CPU в раскладке [KV, nC, C, dh]; на GPU остаются
sink, хвост (последние `window_chunks` чанков + незаконченный) и сводки чанков для выбора. На каждом новом токене
слой выбирает `sel_k` чанков на KV-группу (общий выбор для голов группы: копий в rep раз меньше, чем по головам),
собирает их на CPU, копирует на GPU и считает внимание по sink + выбранному + хвосту. Режим `full` копирует все
чанки (эталон «полное внимание с кэшем на CPU»).

    from engram.hf_offload import offload
    out = model(ids, past_key_values=cache, use_cache=True)            # префилл на GPU (sdpa)
    offload(model, cache, chunk=32, window_chunks=32, sel_k=256, score="pool", pool="pool.pt")
    out = model(next_id, past_key_values=cache, use_cache=True)        # шаги — с чтением выбранного с CPU

Для контекста, полный кэш которого не влезает в GPU (1M), — `prefill(model, ids, cache, step=32768, **kw)`: первый
кусок считается обычно, дальше каждый кусок видит префикс с CPU блоками (точное полное внимание, flash + слияние
по logsumexp), после куска законченные чанки уезжают на CPU.
"""
import types
import torch

from engram.hf_kvsel import pool_reps


def _pin(t):
    return t.pin_memory() if torch.cuda.is_available() else t


def _pinned(*shape, dtype):
    """Пустой буфер в закреплённой памяти точного размера. torch.empty(pin_memory=True) округляет до степени двойки
    (на 512k RSS вышел 150 ГБ вместо 72), поэтому регистрируем обычную память через cudaHostRegister."""
    t = torch.empty(*shape, dtype=dtype)
    if torch.cuda.is_available() and t.numel():
        import weakref
        rt = torch.cuda.cudart()
        if int(rt.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)) == 0:
            weakref.finalize(t, rt.cudaHostUnregister, t.data_ptr())
    return t


NAME = "engram_offload"


def _pref(st, nm):
    """Префикс [KV,nP,...] из буфера с запасом."""
    return st[nm][:, :st["nP"]]


def _attn_part(q, k, v, scale, causal):
    """Внимание с logsumexp. q [H,T,dh], k/v [KV,L,dh] -> (o [H,T,dh] fp32, lse [H,T] fp32)."""
    H, KV = q.shape[0], k.shape[0]
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
        o, lse = torch.ops.aten._scaled_dot_product_flash_attention(q[None], k[None], v[None], 0.0, causal, False,
                                                                     scale=scale)[:2]
        return o[0].float(), lse[0].float()
    qf = q.float().view(KV, H // KV, *q.shape[1:])
    a = torch.einsum("grtd,gld->grtl", qf, k.float()) * scale
    if causal:
        T, L = a.shape[-2:]
        a = a.masked_fill(torch.ones(T, L, dtype=torch.bool, device=a.device).triu(L - T + 1), float("-inf"))
    lse = a.logsumexp(-1)
    o = torch.einsum("grtl,gld->grtd", (a - lse[..., None]).exp(), v.float())
    return o.reshape(q.shape).float(), lse.reshape(H, -1)


def _merge(parts):
    lse = torch.stack([l for _, l in parts]).logsumexp(0)
    return sum(o * (l - lse).exp()[..., None] for o, l in parts)


def _prefill_attention(st, query, key, value, scale, block=65536):
    """Кусок префилла: точное внимание по префиксу на CPU (блоками), старому хвосту и новым токенам (каузально)."""
    q = query[0]
    T, dev = q.shape[1], q.device
    KV, nP, C, dh = st["k"].shape[0], st["nP"], st["k"].shape[2], st["k"].shape[3]
    parts = []
    for c0 in range(0, nP, max(block // C, 1)):
        c1 = min(nP, c0 + max(block // C, 1))
        kb = torch.stack([st["k"][g, c0:c1].to(dev, non_blocking=True) for g in range(KV)]).view(KV, -1, dh)
        vb = torch.stack([st["v"][g, c0:c1].to(dev, non_blocking=True) for g in range(KV)]).view(KV, -1, dh)
        parts.append(_attn_part(q, kb, vb, scale, False))
    n_old = key.shape[2] - T
    if n_old:
        parts.append(_attn_part(q, key[0, :, :n_old], value[0, :, :n_old], scale, False))
    parts.append(_attn_part(q, key[0, :, n_old:], value[0, :, n_old:], scale, True))
    return _merge(parts).to(query.dtype).transpose(0, 1)[None], None


def _tail_update(self, key_states, value_states, *args, **kwargs):
    n, t = self._off_n, key_states.shape[-2]
    if n + t > self._off_k.shape[-2]:
        cap = max(2 * self._off_k.shape[-2], n + t)
        for nm in ("_off_k", "_off_v"):
            old = getattr(self, nm)
            new = old.new_empty(*old.shape[:-2], cap, old.shape[-1])
            new[..., :n, :] = old[..., :n, :]
            setattr(self, nm, new)
    self._off_k[..., n:n + t, :] = key_states
    self._off_v[..., n:n + t, :] = value_states
    self._off_n = n + t
    self.keys, self.values = self._off_k[..., :n + t, :], self._off_v[..., :n + t, :]
    return self.keys, self.values


def _seq_len(self, *a, **kw):
    return self._off_start + self._off_n


def _mask_sizes(self, cache_position, *a, **kw):
    return self._off_start + self._off_n + cache_position.shape[0], 0


def offload_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """key/value — только хвост на GPU; префикс — в module._off (CPU + сводки на GPU)."""
    st = getattr(module, "_off", None)
    B, H, T, dh = query.shape
    if st is not None and T > 1:
        return _prefill_attention(st, query, key, value, scaling if scaling is not None else dh ** -0.5)
    if st is None:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    cfg = st["cfg"]
    C, S, K = cfg["chunk"], cfg["sink_chunks"], cfg["sel_k"]
    KV = key.shape[1]
    rep = H // KV
    scale = scaling if scaling is not None else dh ** -0.5
    q = query[0, :, 0].float()                                                  # [H,dh]
    qq = q.view(KV, rep, dh)
    nP = st["nP"]                                                               # чанков префикса на CPU
    dev = query.device
    if cfg["mode"] == "full":
        ks = torch.stack([st["k"][g, :nP].to(dev, non_blocking=True) for g in range(KV)]).view(KV, nP * C, dh)
        vs = torch.stack([st["v"][g, :nP].to(dev, non_blocking=True) for g in range(KV)]).view(KV, nP * C, dh)
    else:
        sc = cfg["score"]
        if sc == "quest":
            qs = qq.to(st["kmax"].dtype)
            g = (torch.einsum("grd,gnd->grn", qs.clamp_min(0), _pref(st, "kmax"))
                 + torch.einsum("grd,gnd->grn", qs.clamp_max(0), _pref(st, "kmin"))).float().sum(1)
        else:
            g = torch.einsum("grd,gnmd->grnm", qq.to(st["reps"].dtype), _pref(st, "reps")).float()
            g = (torch.logsumexp(g * scale, -1) * st["t"]).logsumexp(1)
        g[:, :S] = float("-inf")                                                # sink и так на GPU
        k_ = min(K, nP - S)
        idx = g.topk(k_, -1).indices                                            # [KV,k]
        if "slot_k" in st:                                                      # кэш чанков на GPU: копируем только новые
            ks, vs = _slots(st, idx, KV, nP, C, dh, k_, dev)
        else:
            cap = st["k"].shape[1]
            flat = (torch.arange(KV, device=dev)[:, None] * cap + idx).reshape(-1).cpu()
            stk, stv = st["stk"][:KV * k_], st["stv"][:KV * k_]
            torch.index_select(st["k"].view(KV * cap, C, dh), 0, flat, out=stk)
            torch.index_select(st["v"].view(KV * cap, C, dh), 0, flat, out=stv)
            ks = stk.to(dev, non_blocking=True).view(KV, k_ * C, dh)
            vs = stv.to(dev, non_blocking=True).view(KV, k_ * C, dh)
        ks = torch.cat([st["sink_k"], ks], 1); vs = torch.cat([st["sink_v"], vs], 1)
    kk = torch.cat([ks, key[0]], 1).float(); vv = torch.cat([vs, value[0]], 1).float()   # [KV,L,dh]
    p = (torch.einsum("grd,gld->grl", qq, kk) * scale).softmax(-1)
    y = torch.einsum("grl,gld->grd", p, vv).reshape(H, dh)
    return y.to(query.dtype)[None, None], None


def _slots(st, idx, KV, nP, C, dh, k_, dev):
    """Выбранные чанки берутся из кэша слотов на GPU; с CPU копируются только промахи (соседние токены выбирают
    почти те же чанки). Вытесняется давно не нужный слот (LRU), слоты текущего выбора защищены."""
    import numpy as np
    sel = idx.cpu().numpy()                                                     # [KV,k]
    where, owner, last = st["where"], st["owner"], st["last"]
    st["step"] += 1
    sl = where[np.arange(KV)[:, None], sel]                                     # [KV,k] слот или -1
    rows, dg, ds = [], [], []
    for g in range(KV):
        miss = sl[g] < 0
        nm = int(miss.sum())
        if nm:
            lg = last[g].astype(np.float64)
            lg[sl[g][~miss]] = np.inf                                           # не вытеснять нужное сейчас
            vic = np.argpartition(lg, nm - 1)[:nm] if nm < lg.size else np.arange(nm)
            old = owner[g, vic]
            where[g, old[old >= 0]] = -1
            ch = sel[g][miss]
            owner[g, vic] = ch; where[g, ch] = vic; sl[g][miss] = vic
            rows.append(g * st["k"].shape[1] + ch); dg.append(np.full(nm, g)); ds.append(vic)
        last[g, sl[g]] = st["step"]
    st["miss"] += sum(map(len, rows)); st["tot"] += sel.size
    if rows:
        rows = torch.from_numpy(np.concatenate(rows)); n = rows.numel()
        stk, stv = st["stk"][:n], st["stv"][:n]
        cap = st["k"].shape[1]
        torch.index_select(st["k"].view(KV * cap, C, dh), 0, rows, out=stk)
        torch.index_select(st["v"].view(KV * cap, C, dh), 0, rows, out=stv)
        gi = torch.from_numpy(np.concatenate(dg)).to(dev, non_blocking=True)
        si = torch.from_numpy(np.concatenate(ds)).to(dev, non_blocking=True)
        st["slot_k"][gi, si] = stk.to(dev, non_blocking=True)
        st["slot_v"][gi, si] = stv.to(dev, non_blocking=True)
    sl_t = torch.from_numpy(sl).to(dev, non_blocking=True)
    ar = torch.arange(KV, device=dev)[:, None]
    return st["slot_k"][ar, sl_t].reshape(KV, k_ * C, dh), st["slot_v"][ar, sl_t].reshape(KV, k_ * C, dh)


def _summ(st, kc, li):
    """Сводки для выбора по чанкам kc [KV,n,C,dh] (на GPU)."""
    cfg = st["cfg"]
    if cfg["score"] == "quest":
        return dict(kmax=kc.amax(2), kmin=kc.amin(2))
    P = st["pool"]
    return dict(reps=pool_reps(kc.float()[None], P["P"].to(kc.device))[0])


def _append(st, kc, vc, li):
    """Дописать законченные чанки kc/vc [KV,n,C,dh] (GPU) в префикс на CPU и их сводки на GPU."""
    n0, n = st["nP"], kc.shape[1]
    if n0 + n > st["k"].shape[1]:
        raise RuntimeError(f"offload: не хватает запаса префикса ({n0 + n} > {st['k'].shape[1]} чанков), увеличьте capacity")
    for nm, x in (("k", kc), ("v", vc)):
        st[nm][:, n0:n0 + n].copy_(x.cpu())
    for nm, x in _summ(st, kc, li).items():
        st[nm][:, n0:n0 + n] = x.to(st[nm].dtype)
    st["nP"] = n0 + n
    if "where" in st:
        import numpy as np
        st["where"] = np.concatenate([st["where"], np.full((st["where"].shape[0], n), -1, np.int64)], 1)


@torch.no_grad()
def offload(model, cache, chunk=32, window_chunks=32, sink_chunks=1, sel_k=256, score="pool", pool=None, mode="sparse",
            gpu_slots=0, sum_dtype=torch.float32, capacity=None):
    """Перенести префикс кэша на CPU и включить чтение выбранных чанков. mode: sparse | full.
    gpu_slots > 0: кэш выбранных чанков на GPU на столько чанков на KV-группу (>= sel_k; например 2·sel_k),
    с CPU копируются только промахи. sum_dtype=torch.bfloat16 — сводки для выбора вдвое меньше на GPU.
    capacity — сколько токенов всего поместится в префикс (для дальнейшего `compact`/`prefill`); по умолчанию текущая длина."""
    if isinstance(pool, str):
        pool = torch.load(pool, map_location="cpu")
    from transformers import AttentionInterface
    AttentionInterface.register(NAME, offload_attention)
    cfg = dict(chunk=chunk, sink_chunks=sink_chunks, sel_k=sel_k, score=score, mode=mode, window_chunks=window_chunks)
    C, W = chunk, window_chunks
    mods = {m.layer_idx: m for m in model.modules() if hasattr(m, "layer_idx") and hasattr(m, "k_proj")}
    for li, layer in enumerate(cache.layers):
        if li not in mods or not isinstance(getattr(layer, "keys", None), torch.Tensor):
            continue
        k, v = layer.keys[0], layer.values[0]                                   # [KV,N,dh]
        KV, N, dh = k.shape
        nP = N // C - W                                                         # чанки на CPU
        if nP <= sink_chunks:
            continue
        cap = max(nP, (capacity or 0) // C)
        st = dict(cfg=cfg, nP=0, pool=pool[str(li)] if score != "quest" else None,
                  k=_pinned(KV, cap, C, dh, dtype=k.dtype), v=_pinned(KV, cap, C, dh, dtype=k.dtype),
                  sink_k=k[:, :sink_chunks * C].clone(), sink_v=v[:, :sink_chunks * C].clone())
        if score == "quest":
            st["kmax"], st["kmin"] = (k.new_empty(KV, cap, dh, dtype=sum_dtype) for _ in range(2))
        else:
            st["reps"] = k.new_empty(KV, cap, st["pool"]["P"].shape[1], dh, dtype=sum_dtype)
            st["t"] = st["pool"]["t"].to(k.device).float().exp().view(KV, -1, 1)
        st["stk"] = _pinned(KV * sel_k, C, dh, dtype=k.dtype); st["stv"] = _pinned(KV * sel_k, C, dh, dtype=k.dtype)
        if gpu_slots and mode == "sparse":
            import numpy as np
            ns = max(gpu_slots, min(sel_k, nP))
            st.update(slot_k=k.new_empty(KV, ns, C, dh), slot_v=k.new_empty(KV, ns, C, dh),
                      where=np.full((KV, 0), -1, np.int64), owner=np.full((KV, ns), -1, np.int64),
                      last=np.zeros((KV, ns), np.int64), step=0, miss=0, tot=0)
        for c0 in range(0, nP, 4096):                                           # кусками: сводки на 1M не раздувают GPU
            c1 = min(nP, c0 + 4096)
            _append(st, k[:, c0 * C:c1 * C].reshape(KV, -1, C, dh), v[:, c0 * C:c1 * C].reshape(KV, -1, C, dh), li)
        mods[li]._off = st
        tail_k, tail_v = k[:, nP * C:], v[:, nP * C:]
        n = tail_k.shape[1]
        layer._off_k = tail_k.new_empty(1, KV, n + 1024, dh); layer._off_k[0, :, :n] = tail_k
        layer._off_v = tail_v.new_empty(1, KV, n + 1024, dh); layer._off_v[0, :, :n] = tail_v
        layer._off_n, layer._off_start = n, nP * C
        layer.keys, layer.values = layer._off_k[..., :n, :], layer._off_v[..., :n, :]
        layer.update = types.MethodType(_tail_update, layer)
        layer.get_seq_length = types.MethodType(_seq_len, layer)
        layer.get_mask_sizes = types.MethodType(_mask_sizes, layer)
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = NAME
    model.config._attn_implementation = NAME
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache


@torch.no_grad()
def compact(model, cache, shrink=False):
    """Перенести законченные чанки хвоста (старше окна) на CPU. Вызывать после куска префилла."""
    mods = {m.layer_idx: m for m in model.modules() if hasattr(m, "layer_idx") and hasattr(m, "k_proj")}
    for li, layer in enumerate(cache.layers):
        st = getattr(mods.get(li), "_off", None)
        if st is None:
            continue
        C, W = st["cfg"]["chunk"], st["cfg"]["window_chunks"]
        n = layer._off_n
        m = n // C - W
        if m <= 0:
            continue
        KV, dh = layer._off_k.shape[1], layer._off_k.shape[-1]
        _append(st, layer._off_k[0, :, :m * C].reshape(KV, m, C, dh), layer._off_v[0, :, :m * C].reshape(KV, m, C, dh), li)
        for nm in ("_off_k", "_off_v"):
            b = getattr(layer, nm)
            b[..., :n - m * C, :] = b[..., m * C:n, :].clone()
        layer._off_n, layer._off_start = n - m * C, layer._off_start + m * C
        if shrink and layer._off_k.shape[-2] > layer._off_n + 2048:            # после префилла хвост-буфер не нужен большим
            for nm in ("_off_k", "_off_v"):
                b = getattr(layer, nm)
                setattr(layer, nm, b[..., :layer._off_n + 1024, :].clone())
        layer.keys, layer.values = layer._off_k[..., :layer._off_n, :], layer._off_v[..., :layer._off_n, :]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def prefill(model, ids, cache, step=32768, **kw):
    """Префилл длинного контекста кусками по `step` токенов с кэшем на CPU. Возвращает логиты последнего токена.
    kw — параметры `offload` (capacity по умолчанию = длина ids)."""
    kw.setdefault("capacity", ids.shape[1])
    first = max(step, (kw.get("window_chunks", 32) + kw.get("sink_chunks", 1) + 1) * kw.get("chunk", 32))
    out = model(ids[:, :first], past_key_values=cache, use_cache=True, logits_to_keep=1)
    offload(model, cache, **kw)
    for s0 in range(first, ids.shape[1], step):
        out = model(ids[:, s0:s0 + step], past_key_values=cache, use_cache=True, logits_to_keep=1)
        compact(model, cache, shrink=s0 + step >= ids.shape[1])
    return out.logits[:, -1]
