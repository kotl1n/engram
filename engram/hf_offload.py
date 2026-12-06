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
"""
import types
import torch

from engram.hf_kvsel import pool_reps


def _pin(t):
    return t.pin_memory() if torch.cuda.is_available() else t

NAME = "engram_offload"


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
    if st is None or T != 1:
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
        ks = st["k"].view(KV, nP * C, dh).to(dev, non_blocking=True)
        vs = st["v"].view(KV, nP * C, dh).to(dev, non_blocking=True)
    else:
        sc = cfg["score"]
        if sc == "quest":
            g = (torch.einsum("grd,gnd->grn", qq.clamp_min(0), st["kmax"]) + torch.einsum("grd,gnd->grn", qq.clamp_max(0), st["kmin"])).sum(1)
        else:
            g = (torch.logsumexp(torch.einsum("grd,gnmd->grnm", qq, st["reps"]) * scale, -1) * st["t"]).logsumexp(1)
        g[:, :S] = float("-inf")                                                # sink и так на GPU
        k_ = min(K, nP - S)
        idx = g.topk(k_, -1).indices                                            # [KV,k]
        if "slot_k" in st:                                                      # кэш чанков на GPU: копируем только новые
            ks, vs = _slots(st, idx, KV, nP, C, dh, k_, dev)
        else:
            flat = (torch.arange(KV, device=dev)[:, None] * nP + idx).reshape(-1).cpu()
            stk, stv = st["stk"][:KV * k_], st["stv"][:KV * k_]
            torch.index_select(st["k"].view(KV * nP, C, dh), 0, flat, out=stk)
            torch.index_select(st["v"].view(KV * nP, C, dh), 0, flat, out=stv)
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
            rows.append(g * nP + ch); dg.append(np.full(nm, g)); ds.append(vic)
        last[g, sl[g]] = st["step"]
    st["miss"] += sum(map(len, rows)); st["tot"] += sel.size
    if rows:
        rows = torch.from_numpy(np.concatenate(rows)); n = rows.numel()
        stk, stv = st["stk"][:n], st["stv"][:n]
        torch.index_select(st["k"].view(KV * nP, C, dh), 0, rows, out=stk)
        torch.index_select(st["v"].view(KV * nP, C, dh), 0, rows, out=stv)
        gi = torch.from_numpy(np.concatenate(dg)).to(dev, non_blocking=True)
        si = torch.from_numpy(np.concatenate(ds)).to(dev, non_blocking=True)
        st["slot_k"][gi, si] = stk.to(dev, non_blocking=True)
        st["slot_v"][gi, si] = stv.to(dev, non_blocking=True)
    sl_t = torch.from_numpy(sl).to(dev, non_blocking=True)
    ar = torch.arange(KV, device=dev)[:, None]
    return st["slot_k"][ar, sl_t].reshape(KV, k_ * C, dh), st["slot_v"][ar, sl_t].reshape(KV, k_ * C, dh)


@torch.no_grad()
def offload(model, cache, chunk=32, window_chunks=32, sink_chunks=1, sel_k=256, score="pool", pool=None, mode="sparse",
            gpu_slots=0):
    """Перенести префикс кэша на CPU и включить чтение выбранных чанков. mode: sparse | full.
    gpu_slots > 0: кэш выбранных чанков на GPU на столько чанков на KV-группу (>= sel_k; например 2·sel_k),
    с CPU копируются только промахи."""
    if isinstance(pool, str):
        pool = torch.load(pool, map_location="cpu")
    from transformers import AttentionInterface
    AttentionInterface.register(NAME, offload_attention)
    cfg = dict(chunk=chunk, sink_chunks=sink_chunks, sel_k=sel_k, score=score, mode=mode)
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
        kc = k[:, :nP * C].reshape(KV, nP, C, dh)
        st = dict(cfg=cfg, nP=nP,
                  k=_pin(kc.cpu().contiguous()), v=_pin(v[:, :nP * C].reshape(KV, nP, C, dh).cpu().contiguous()),
                  sink_k=k[:, :sink_chunks * C].clone(), sink_v=v[:, :sink_chunks * C].clone())
        if score == "quest":
            st["kmax"], st["kmin"] = kc.float().amax(2), kc.float().amin(2)
        else:
            P = pool[str(li)]
            st["reps"] = pool_reps(kc.float()[None], P["P"].to(k.device))[0]
            st["t"] = P["t"].to(k.device).float().exp().view(KV, -1, 1)
        st["stk"] = _pin(torch.empty(KV * sel_k, C, dh, dtype=k.dtype)); st["stv"] = _pin(torch.empty_like(st["stk"]))
        if gpu_slots and mode == "sparse":
            import numpy as np
            ns = max(gpu_slots, min(sel_k, nP))
            st.update(slot_k=k.new_empty(KV, ns, C, dh), slot_v=k.new_empty(KV, ns, C, dh),
                      where=np.full((KV, nP), -1, np.int64), owner=np.full((KV, ns), -1, np.int64),
                      last=np.zeros((KV, ns), np.int64), step=0, miss=0, tot=0)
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
