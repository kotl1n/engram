"""
kvsel для готовых моделей Hugging Face (Qwen3, Qwen3.5 / Ternary Bonsai и др.) без изменения их весов.

Подключается как attention interface transformers: модель сама считает q/k/v (q_norm, k_norm, RoPE, GQA,
гейт на выходе — всё штатно), а вместо полного внимания по всей длине каждый токен видит:
  - sink: первые `sink_chunks` чанков (опорные токены, без них предобученная модель разваливается);
  - окно: текущий + (window_chunks-1) предыдущих чанков, точно;
  - добор: `sel_k` чанков вне окна с наибольшей суммой по головам q·mean(K чанка), точно, на настоящих позициях.
Всё — один softmax (слияние по logsumexp). Ключи памяти берутся с RoPE на своих позициях, поэтому без обучения
это разреженное внимание в духе Quest/NSA внутри обученной длины контекста базы; роутер и сжатие позиций
для выхода за неё — следующий шаг.

    from engram.hf_kvsel import enable
    enable(model, chunk=64, window_chunks=16, sel_k=8)     # model — AutoModelForCausalLM
    model(ids)                                              # префилл/оценка параллельно

Длинные последовательности (T > (sink+window)·chunk) идут через kvsel; пошаговое декодирование по одному токену
(B=1) — через _decode_step: читаются только sink, окно и выбранные чанки, сводки чанков кэшируются на модуле;
короткие входы — через исходную реализацию (sdpa). Линейные слои гибридных моделей не трогаются.
"""
import math
import torch
import torch.nn.functional as F

from engram.kv_chunks import pool_reps, quest_scores

NAME = "engram_kvsel"
HYBRID_NAME = "engram_kvsel_hybrid"
_PAD = 128          # flex_attention: длина кратна блоку
_fx = {}


def _flex(q):
    """На GPU — скомпилированный flex_attention (иначе материализует T×T и падает по памяти на длинах)."""
    from torch.nn.attention.flex_attention import flex_attention
    if not q.is_cuda:
        return flex_attention
    if "f" not in _fx:
        import torch._dynamo
        # каждая новая длина/маска — перекомпиляция; при исчерпании лимита flex молча уходит в eager и материализует T×T
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 512)
        _fx["f"] = torch.compile(flex_attention, dynamic=False)
    return _fx["f"]


def _merge(y1, l1, y2, l2):
    l1, l2 = l1.float(), l2.float()
    ok = torch.isfinite(l2)
    l2 = torch.where(ok, l2, torch.full_like(l2, -1e30))
    l = torch.logaddexp(l1, l2)
    y = y1.float() * torch.exp(l1 - l)[..., None] + torch.where(ok[..., None], y2.float(), 0.0) * torch.exp(l2 - l)[..., None]
    return y


def pool_score(qq, reps, scale):
    """Оценка log-массы внимания на чанк: logsumexp_m(q·r_m)·scale. qq [B,KV,rep,t,dh] -> [B,KV,rep,t,nC]."""
    return torch.logsumexp(torch.einsum("bgrtd,bgnmd->bgrtnm", qq, reps) * scale, -1)


def _summaries(module, cfg, key):
    """Сводки законченных чанков для выбора (Quest: max/min K; pool: представители; mean: среднее), с кэшем на модуле:
    при декодировании досчитываются только новые чанки, весь кэш ключей не перечитывается."""
    C = cfg["chunk"]
    sc = cfg.get("score", "mean")
    KV, Tk, dh = key.shape[1], key.shape[2], key.shape[3]
    nfull = Tk // C
    st = getattr(module, "_kvsel_sum", None)
    # кэш годен только для продолжения той же генерации: ключей ровно на один больше, чем в прошлый раз
    if st is None or Tk != st["Tk"] + 1 or st["sc"] != sc:
        st = dict(n=0, sc=sc, parts=[])
    st["Tk"] = Tk
    if st["n"] < nfull:
        kch = key[0, :, st["n"] * C:nfull * C].float().view(KV, nfull - st["n"], C, dh)
        if sc == "quest":
            new = (kch.amax(2), kch.amin(2))
        elif sc == "pool":
            P = cfg["pool"][str(module.layer_idx)]
            new = (pool_reps(kch[None], P["P"].to(key.device))[0],)
        else:
            new = (kch.mean(2),)
        st["parts"] = [torch.cat([a, b], 1) for a, b in zip(st["parts"], new)] if st["parts"] else list(new)
        st["n"] = nfull
    module._kvsel_sum = st
    return st["parts"]


def _decode_step(module, cfg, query, key, value, scaling):
    """Один новый токен (B=1): sink + окно + sel_k чанков, выбранных по сводкам; читаются только эти K/V."""
    C, W, S, K = cfg["chunk"], cfg["window_chunks"], cfg["sink_chunks"], cfg["sel_k"]
    _, H, _, dh = query.shape
    KV, Tk = key.shape[1], key.shape[2]
    rep = H // KV
    scale = scaling if scaling is not None else dh ** -0.5
    qc = (Tk - 1) // C                                            # чанк текущего токена
    lo = (qc - W + 1) * C                                         # начало окна
    ncand = qc - W + 1 - S                                        # кандидаты: чанки [S, qc-W]
    parts = _summaries(module, cfg, key)
    sc, grp = cfg.get("score", "mean"), cfg.get("per_group", False)
    t = cfg["pool"][str(module.layer_idx)]["t"].to(query.device).float().exp().view(KV, rep, 1) if sc == "pool" else None
    if cfg.get("compile_decode") == "graph" and getattr(key, "_base", None) is not None and sc in ("quest", "mean"):
        return _decode_graph(module, cfg, query, key, value, scale, rep, sc, grp)
    f = _decode_math
    if cfg.get("compile_decode") and query.is_cuda:
        if "dec" not in _fx:
            _fx["dec"] = torch.compile(_decode_math, dynamic=True)
        f = _fx["dec"]
    return f(query, key, value, parts, t, C, W, S, K, H, KV, rep, dh, scale, Tk, qc, lo, ncand, sc, grp)


def _decode_graph(module, cfg, query, key, value, scale, rep, sc, grp):
    """Шаг с постоянными формами (для CUDA graph): буфер кэша полной ёмкости (grow_cache), сводки — в буферах
    ёмкости, длина — тензором на GPU. Компилируется в torch.compile(mode="reduce-overhead"): шаг слоя — один граф."""
    C = cfg["chunk"]
    base_k, base_v = key._base, value._base                             # [1,KV,cap,dh] — буферы grow_cache
    Tk = key.shape[2]
    st = getattr(module, "_kvsel_g", None)
    if st is None or st["bk"] is not base_k or Tk != st["Tk"] + 1:
        cap = base_k.shape[2]
        KV, dh = base_k.shape[1], base_k.shape[3]
        z = base_k.new_zeros(KV, cap // C, dh, dtype=torch.float32)
        st = dict(bk=base_k, n=0, p0=z, p1=z.clone() if sc == "quest" else z, n_t=torch.zeros((), dtype=torch.long, device=key.device))
        if key.is_cuda:
            for x in (st["p0"], st["p1"], st["n_t"], base_k, base_v):
                torch._dynamo.mark_static_address(x)
        module._kvsel_g = st
    st["Tk"] = Tk
    nf = Tk // C
    if st["n"] < nf:                                                    # досчитать сводки законченных чанков
        kch = base_k[0, :, st["n"] * C:nf * C].float().view(base_k.shape[1], nf - st["n"], C, -1)
        if sc == "quest":
            st["p0"][:, st["n"]:nf] = kch.amax(2); st["p1"][:, st["n"]:nf] = kch.amin(2)
        else:
            st["p0"][:, st["n"]:nf] = kch.mean(2)
        st["n"] = nf
    st["n_t"].fill_(Tk)
    f = _decode_static
    if query.is_cuda:
        if "graph" not in _fx:
            _fx["graph"] = torch.compile(_decode_static, mode="reduce-overhead", fullgraph=True)
        f = _fx["graph"]
    return f(query, base_k, base_v, st["p0"], st["p1"], st["n_t"], C, cfg["window_chunks"], cfg["sink_chunks"],
             cfg["sel_k"], rep, scale, sc, grp), None


def _decode_static(q4, bk, bv, p0, p1, n, C, W, S, K, rep, scale, sc, grp):
    """Как _decode_math, но все формы постоянны: длина n — тензор, лишнее маскируется."""
    H, dh = q4.shape[1], q4.shape[3]
    Kb, Vb = bk[0], bv[0]                                               # [KV,cap,dh]
    KV, cap = Kb.shape[0], Kb.shape[1]
    nC = p0.shape[1]
    dev = q4.device
    q = q4[0, :, 0].float()
    qq = q.view(KV, rep, dh)
    qc = (n - 1) // C
    j = torch.arange(nC, device=dev)
    cand = (j >= S) & (j <= qc - W)
    if sc == "quest":
        g = quest_scores(qq[None, :, :, None], p1[None], p0[None])[0, :, :, 0]
    else:
        g = torch.einsum("grd,gnd->grn", qq, p0)
    if grp == "head":
        g = g.reshape(H, nC)
    else:
        g = g.sum((1,) if grp else (0, 1), keepdim=True).expand(KV, rep, nC).reshape(H, nC)
    g = g.masked_fill(~cand, float("-inf"))
    val, idx = g.topk(min(K, nC), -1)                                   # [H,K]
    pos = (idx[:, :, None] * C + torch.arange(C, device=dev)).reshape(H, -1)
    hg = torch.arange(H, device=dev) // rep
    ks, vs = Kb[hg[:, None], pos], Vb[hg[:, None], pos]                 # [H,K·C,dh]
    ls = torch.einsum("hd,hld->hl", q, ks.float())
    ls = ls.masked_fill(~torch.isfinite(val).repeat_interleave(C, 1), float("-inf"))
    lo = (qc - W + 1) * C
    wpos = lo + torch.arange((W + 1) * C, device=dev)
    wok = (wpos < n) & (wpos >= S * C)
    wpos = wpos.clamp(0, cap - 1)
    kw, vw = Kb[:, wpos], Vb[:, wpos]                                   # [KV,L,dh]
    lw = torch.einsum("grd,gld->grl", qq, kw.float()).reshape(H, -1).masked_fill(~wok, float("-inf"))
    ksk, vsk = Kb[:, :S * C], Vb[:, :S * C]
    lk = torch.einsum("grd,gld->grl", qq, ksk.float()).reshape(H, -1)
    p = torch.cat([lk, lw, ls], -1).mul(scale).softmax(-1)
    a, b = lk.shape[1], lw.shape[1]
    y = (torch.einsum("grl,gld->grd", p[:, :a].reshape(KV, rep, a), vsk.float())
         + torch.einsum("grl,gld->grd", p[:, a:a + b].reshape(KV, rep, b), vw.float())).reshape(H, dh) \
        + torch.einsum("hl,hld->hd", p[:, a + b:], vs.float())
    return y.to(q4.dtype)[None, None]


def _decode_math(query, key, value, parts, t, C, W, S, K, H, KV, rep, dh, scale, Tk, qc, lo, ncand, sc, grp):
    q = query[0, :, 0].float()                                    # [H,dh]
    qq = q.view(KV, rep, dh)
    parts = [p[:, S:S + ncand] for p in parts]
    if sc == "quest":
        g = quest_scores(qq[None, :, :, None], parts[1][None], parts[0][None])[0, :, :, 0]
    elif sc == "pool":
        g = torch.logsumexp(torch.einsum("grd,gnmd->grnm", qq, parts[0]) * scale, -1) * t
    else:
        g = torch.einsum("grd,gnd->grn", qq, parts[0])
    if grp == "head":
        g = g.reshape(H, ncand)
    else:
        dims = (1,) if grp else (0, 1)
        g = g.logsumexp(dims, keepdim=True) if sc == "pool" else g.sum(dims, keepdim=True)
        g = g.expand(KV, rep, ncand).reshape(H, ncand)
    idx = g.topk(min(K, ncand), -1).indices + S                    # [H,K] номера чанков
    pos = (idx[:, :, None] * C + torch.arange(C, device=q.device)).reshape(H, -1)   # [H,K·C]
    hg = torch.arange(H, device=q.device) // rep
    ks, vs = key[0][hg[:, None], pos], value[0][hg[:, None], pos]   # [H,K·C,dh] — только выбранные чанки
    loc = torch.cat([torch.arange(S * C, device=q.device), torch.arange(lo, Tk, device=q.device)])
    kw, vw = key[0][:, loc], value[0][:, loc]                      # [KV,L,dh] — sink + окно
    lw = torch.einsum("grd,gld->grl", qq, kw.float()).reshape(H, -1)
    ls = torch.einsum("hd,hld->hl", q, ks.float())
    p = torch.cat([lw, ls], -1).mul(scale).softmax(-1)
    L = lw.shape[1]
    y = torch.einsum("grl,gld->grd", p[:, :L].reshape(KV, rep, L), vw.float()).reshape(H, dh) + torch.einsum("hl,hld->hd", p[:, L:], vs.float())
    return y.to(query.dtype)[None, None], None


def kvsel_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """query [B,H,T,dh], key/value [B,KV,Tk,dh] (с RoPE). -> ([B,T,H,dh], None)."""
    from torch.nn.attention.flex_attention import create_block_mask
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    cfg = module.config.engram_kvsel
    C, W, S, K = cfg["chunk"], cfg["window_chunks"], cfg["sink_chunks"], cfg["sel_k"]
    B, H, T, dh = query.shape
    if T > 1 and hasattr(module, "_kvsel_sum"):
        # A new prompt may end at the same length as the previous generation.
        del module._kvsel_sum
    if (cfg.get("dense_prefill") and T > 1) or (T == 1 and key.shape[2] <= cfg.get("dense_decode_until", 0)):
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if getattr(module.config, "_attn_implementation", None) == HYBRID_NAME and attention_mask is not None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if T == 1 and B == 1 and key.shape[2] > (S + W + K) * C:      # пошаговое декодирование: читаем только выбранное
        return _decode_step(module, cfg, query, key, value, scaling)
    # декодирование по нескольку токенов / короткий вход / батч (возможен паддинг) — штатное внимание
    if T != key.shape[2] or T <= (S + W) * C or (B > 1 and attention_mask is not None):
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    scale = scaling if scaling is not None else dh ** -0.5
    if query.is_cuda and cfg.get("prefill_block") and not torch.is_grad_enabled():
        from engram.block_prefill import attend
        out = attend(_flex(query), query, key, value, cfg, module.layer_idx, scale)
        return out.transpose(1, 2).contiguous(), None
    KV = key.shape[1]
    rep = H // KV
    pad = (-T) % math.lcm(C, _PAD)
    q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value))
    Tp = T + pad
    nC = Tp // C

    def win(b, h, qi, kv):
        return (kv <= qi) & ((kv // C >= qi // C - (W - 1)) | (kv // C < S))

    bm1 = create_block_mask(win, None, None, Tp, Tp, device=q.device, _compile=q.is_cuda)
    fa = _flex(q)
    y1, l1 = fa(q, k, v, block_mask=bm1, scale=scale, return_lse=True, enable_gqa=rep > 1)

    with torch.no_grad():     # выбор: сумма по головам q·mean(K) среди чанков вне окна и вне sink
        kch = k.view(B, KV, nC, C, dh).float()
        sc = cfg.get("score", "mean")
        quest, pool = sc == "quest", sc == "pool"
        if quest:     # верхняя граница q·k по чанку (Quest): q+·max(K) + q-·min(K), покомпонентно
            kmax, kmin = kch.amax(3), kch.amin(3)                                       # [B,KV,nC,dh]
        elif pool:    # обученные представители (engram/hf_selector.py)
            P = cfg["pool"][str(module.layer_idx)]
            reps = pool_reps(kch, P["P"].to(q.device))
            tmp = P["t"].to(q.device).float().exp()
        else:
            kc = kch.mean(3)                                                            # [B,KV,nC,dh]
        del kch
        tq = torch.arange(Tp, device=q.device) // C
        n = torch.arange(nC, device=q.device)
        cand = (n[None, :] <= tq[:, None] - W) & (n[None, :] >= S)                        # [Tp,nC]
        grp = cfg.get("per_group", False)            # True: свой выбор у KV-группы; "head": у каждой головы (как Quest)
        G = H if grp == "head" else KV if grp else 1
        sel = torch.zeros(B, G, Tp, nC + 1, dtype=torch.bool, device=q.device)
        st = 1024 if pool else 4096
        for t0 in range(0, Tp, st):                                                      # по кускам: [B,G,st,nC]
            qq = q[:, :, t0:t0 + st].float().view(B, KV, rep, -1, dh)
            if pool:
                g = pool_score(qq, reps, scale) * tmp                                       # [B,KV,rep,t,nC]
                g = g.reshape(B, H, -1, nC) if grp == "head" else g.logsumexp(2) if grp else g.logsumexp((1, 2))[:, None]
            else:
                if quest:
                    g = quest_scores(qq, kmin, kmax)
                else:
                    g = torch.einsum("bgrtd,bgnd->bgrtn", qq, kc)                         # [B,KV,rep,t,nC]
                g = g.reshape(B, H, -1, nC) if grp == "head" else g.sum(2) if grp else g.sum((1, 2))[:, None]
            g = g.masked_fill(~cand[t0:t0 + st], float("-inf"))
            val, idx = g.topk(min(K, nC), -1)
            ok = torch.isfinite(val)
            sel[:, :, t0:t0 + st].scatter_(3, torch.where(ok, idx, nC), ok)
        sel = sel[..., :nC].contiguous()

    if grp == "head":
        def mem(b, h, qi, kv):
            return sel[b, h, qi, kv // C]
    elif grp:
        def mem(b, h, qi, kv):
            return sel[b, h // rep, qi, kv // C]
    else:
        def mem(b, h, qi, kv):
            return sel[b, 0, qi, kv // C]

    bm2 = create_block_mask(mem, B, H if grp else None, Tp, Tp, device=q.device, _compile=q.is_cuda)
    y2, l2 = fa(q, k, v, block_mask=bm2, scale=scale, return_lse=True, enable_gqa=rep > 1)
    y = _merge(y1, l1, y2, l2).to(query.dtype)[:, :, :T]
    return y.transpose(1, 2).contiguous(), None


def enable(model, chunk=64, window_chunks=16, sel_k=8, sink_chunks=1, score="mean", per_group=False, pool=None,
           compile_decode=False, dense_prefill=False, dense_decode_until=0, prefill_block=0):
    """Включить kvsel во всех слоях полного внимания модели (in place). Возвращает модель.
    score: mean | quest | pool (pool — путь к файлу или dict из engram/hf_selector.py)."""
    if prefill_block and (chunk < 16 or chunk & (chunk - 1) or prefill_block < 32
                          or prefill_block & (prefill_block - 1) or prefill_block % chunk):
        raise ValueError("FlexAttention requires power-of-two query/KV blocks and query block >= KV chunk")
    if prefill_block:
        from inspect import signature
        from torch.nn.attention.flex_attention import BlockMask
        if "compute_q_blocks" not in signature(BlockMask.from_kv_blocks).parameters:
            raise ValueError("compact FlexAttention prefill requires PyTorch 2.9 or later")
    if isinstance(pool, str):
        pool = torch.load(pool, map_location="cpu")
    from transformers import AttentionInterface
    name = NAME
    if dense_prefill or dense_decode_until:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
        name = HYBRID_NAME
        AttentionMaskInterface.register(name, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    AttentionInterface.register(name, kvsel_attention)
    cfg = dict(chunk=chunk, window_chunks=window_chunks, sel_k=sel_k, sink_chunks=sink_chunks, score=score, per_group=per_group,
               pool=pool, compile_decode=compile_decode, dense_prefill=dense_prefill, dense_decode_until=dense_decode_until,
               prefill_block=prefill_block)
    confs = {id(model.config): model.config}
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            confs[id(mod.config)] = mod.config
    for c in confs.values():
        c.engram_kvsel = cfg
        c._attn_implementation = name
        for sub in ("text_config",):
            if hasattr(c, sub):
                getattr(c, sub).engram_kvsel = cfg
                getattr(c, sub)._attn_implementation = name
    return model


def disable(model, impl="sdpa"):
    for mod in model.modules():
        if hasattr(mod, "config") and getattr(mod.config, "_attn_implementation", None) in (NAME, HYBRID_NAME):
            mod.config._attn_implementation = impl
    if getattr(model.config, "_attn_implementation", None) in (NAME, HYBRID_NAME):
        model.config._attn_implementation = impl
    return model


def _grow_update(self, key_states, value_states, *args, **kwargs):
    n, t = self._kvsel_n, key_states.shape[-2]
    if n + t > self._kvsel_k.shape[-2]:                          # запас кончился — удвоить буфер
        cap = max(2 * self._kvsel_k.shape[-2], n + t)
        for name in ("_kvsel_k", "_kvsel_v"):
            old = getattr(self, name)
            new = old.new_empty(*old.shape[:-2], cap, old.shape[-1])
            new[..., :n, :] = old[..., :n, :]
            setattr(self, name, new)
    self._kvsel_k[..., n:n + t, :] = key_states
    self._kvsel_v[..., n:n + t, :] = value_states
    self._kvsel_n = n + t
    self.keys, self.values = self._kvsel_k[..., :n + t, :], self._kvsel_v[..., :n + t, :]
    return self.keys, self.values


def grow_cache(cache, extra=1024):
    """HF DynamicCache на каждом шаге делает torch.cat всего кэша (копия K/V целиком — при 128k это больше половины
    времени шага). Перевести заполненный после префилла кэш на буфер с запасом `extra` позиций: новые K/V пишутся на
    место, слои получают view. Слои без K/V (линейные слои гибридов) не трогаются."""
    import types
    for layer in getattr(cache, "layers", []):
        if not getattr(layer, "is_initialized", False) or not isinstance(getattr(layer, "keys", None), torch.Tensor):
            continue
        k, v = layer.keys, layer.values
        n = k.shape[-2]
        layer._kvsel_k = k.new_empty(*k.shape[:-2], n + extra, k.shape[-1]); layer._kvsel_k[..., :n, :] = k
        layer._kvsel_v = v.new_empty(*v.shape[:-2], n + extra, v.shape[-1]); layer._kvsel_v[..., :n, :] = v
        layer._kvsel_n = n
        layer.keys, layer.values = layer._kvsel_k[..., :n, :], layer._kvsel_v[..., :n, :]
        layer.update = types.MethodType(_grow_update, layer)
    return cache
