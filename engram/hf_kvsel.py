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

Длинные последовательности (T > (sink+window)·chunk) идут через kvsel; короткие и пошаговое декодирование
с HF-кэшем — через исходную реализацию (sdpa). Линейные слои гибридных моделей не трогаются.
"""
import math
import torch
import torch.nn.functional as F

NAME = "engram_kvsel"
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


def pool_reps(kch, P):
    """Обучаемые представители чанка: m взвешенных средних ключей (attention-pooling). kch [B,KV,nC,C,dh], P [KV,m,dh]
    -> [B,KV,nC,m,dh]. При P=0 все представители = mean(K)."""
    w = torch.einsum("bgncd,gmd->bgncm", kch, P.float()) * kch.shape[-1] ** -0.5
    return torch.einsum("bgncm,bgncd->bgnmd", w.softmax(3), kch)


def pool_score(qq, reps, scale):
    """Оценка log-массы внимания на чанк: logsumexp_m(q·r_m)·scale. qq [B,KV,rep,t,dh] -> [B,KV,rep,t,nC]."""
    return torch.logsumexp(torch.einsum("bgrtd,bgnmd->bgrtnm", qq, reps) * scale, -1)


def kvsel_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """query [B,H,T,dh], key/value [B,KV,Tk,dh] (с RoPE). -> ([B,T,H,dh], None)."""
    from torch.nn.attention.flex_attention import create_block_mask
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    cfg = module.config.engram_kvsel
    C, W, S, K = cfg["chunk"], cfg["window_chunks"], cfg["sink_chunks"], cfg["sel_k"]
    B, H, T, dh = query.shape
    if T != key.shape[2] or T <= (S + W) * C:     # декодирование с кэшем / короткий вход: штатное внимание
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    scale = scaling if scaling is not None else dh ** -0.5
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
            elif quest:
                g = torch.einsum("bgrtd,bgnd->bgtn", qq.clamp_min(0), kmax) + torch.einsum("bgrtd,bgnd->bgtn", qq.clamp_max(0), kmin)
            else:
                g = torch.einsum("bgrtd,bgnd->bgtn", qq, kc)
            if pool:
                pass
            elif grp == "head":                                                          # [B,KV,rep,t,n] -> [B,H,t,n]
                g = (torch.einsum("bgrtd,bgnd->bgrtn", qq.clamp_min(0), kmax) + torch.einsum("bgrtd,bgnd->bgrtn", qq.clamp_max(0), kmin)
                     if quest else torch.einsum("bgrtd,bgnd->bgrtn", qq, kc)).reshape(B, H, -1, nC)
            elif not grp:
                g = g.sum(1, keepdim=True)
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


def enable(model, chunk=64, window_chunks=16, sel_k=8, sink_chunks=1, score="mean", per_group=False, pool=None):
    """Включить kvsel во всех слоях полного внимания модели (in place). Возвращает модель.
    score: mean | quest | pool (pool — путь к файлу или dict из engram/hf_selector.py)."""
    if isinstance(pool, str):
        pool = torch.load(pool, map_location="cpu")
    from transformers import AttentionInterface
    AttentionInterface.register(NAME, kvsel_attention)
    cfg = dict(chunk=chunk, window_chunks=window_chunks, sel_k=sel_k, sink_chunks=sink_chunks, score=score, per_group=per_group,
               pool=pool)
    confs = {id(model.config): model.config}
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            confs[id(mod.config)] = mod.config
    for c in confs.values():
        c.engram_kvsel = cfg
        c._attn_implementation = NAME
        for sub in ("text_config",):
            if hasattr(c, sub):
                getattr(c, sub).engram_kvsel = cfg
                getattr(c, sub)._attn_implementation = NAME
    return model


def disable(model, impl="sdpa"):
    for mod in model.modules():
        if hasattr(mod, "config") and getattr(mod.config, "_attn_implementation", None) == NAME:
            mod.config._attn_implementation = impl
    if getattr(model.config, "_attn_implementation", None) == NAME:
        model.config._attn_implementation = impl
    return model
