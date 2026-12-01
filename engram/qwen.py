"""
Конвертация предобученного трансформера (Qwen2/Qwen2.5) в Engram без переобучения базовых весов.

Все исходные веса заморожены. Внимание каждого слоя заменяется на:
  sinks (первые S токенов, всегда видны)        — предобученные LLM на них опираются
  + локальное окно (предыдущий + текущий чанк)  — точный KV, родной RoPE
  + слоты энграмм (k*M)                         — слои >= W
  + перечитанные чанки (r*C токенов)            — слои >= W

Энграммы: M латентов на чанк = взвешенный пулинг скрытых состояний слоя W
(инициализация — средние по M сегментам чанка). Читающий слой l превращает латент в
"псевдотокен" через адаптер U_l (init = I), свою же замороженную input_layernorm и k/v-проекции,
и ставит его на виртуальную позицию сразу перед окном. То есть даже без обучения это
осмысленные ключи/значения в пространстве самой модели.

Перечитывание без обучаемых параметров: K/V выбранного чанка i пересчитываются замороженной
моделью по последовательности [sinks, чанк i-1, чанк i] (на их настоящих позициях).
Для этого на диске нужны только id токенов (4 байта/токен).

Роутер: косинусная близость (случайная ортогональная проекция) скрытого состояния конца
предыдущего чанка и средних энграмм кандидатов — осмысленен до обучения, дообучается.

Обучаемые части: writer (запросы пулинга), router, U_l. Учатся дистилляцией (KL к исходной модели).
"""
import json, math, os, time
from dataclasses import dataclass, asdict, field
import numpy as np
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = float("-inf")


@dataclass
class QwenEngramConfig:
    # базовая модель
    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    tie_word_embeddings: bool = True
    # engram
    chunk: int = 128
    sinks: int = 4
    slots: int = 8
    write_layer: int = 6
    top_k: int = 8
    reread_k: int = 2
    d_sig: int = 64
    mem_offset: int = 0      # виртуальное расстояние слотов энграмм до начала окна (0 -> = chunk)
    route_every: int = 0     # перевыбор памяти каждые R токенов (0 -> = chunk, раз в чанк)
    window_chunks: int = 2   # точное окно при пошаговом инференсе: текущий + (window_chunks-1) предыдущих чанков
    mem_bias: str = "logp"   # смещение внимания на память: logp | renorm (log p среди выбранных k) | zero

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf(cls, hf: dict, **kw):
        rope = hf.get("rope_parameters") or {}
        theta = rope.get("rope_theta", hf.get("rope_theta", 10000.0))
        return cls(vocab_size=hf["vocab_size"], hidden_size=hf["hidden_size"],
                   intermediate_size=hf["intermediate_size"], num_hidden_layers=hf["num_hidden_layers"],
                   num_attention_heads=hf["num_attention_heads"], num_key_value_heads=hf["num_key_value_heads"],
                   rms_norm_eps=hf["rms_norm_eps"], rope_theta=theta,
                   tie_word_embeddings=hf.get("tie_word_embeddings", True), **kw)


# ----------------------------------------------------------------------------
ROPE_FP32 = os.environ.get("ENGRAM_ROPE_FP32", "0") == "1"   # проверить на 1M, потом включить


def rope_cs(pos, dh, theta, dtype):
    # углы в float64: на позициях ~10^6 у float32 ошибка фазы быстрых частот ~0.05 рад.
    # cos/sin и сам поворот — в float32 (ROPE_FP32): в bf16 на больших позициях ошибка ~0.4% во всех
    # измерениях q и k, ~±1 в логитах внимания.
    if ROPE_FP32:
        dtype = torch.float32
    inv = 1.0 / (theta ** (torch.arange(0, dh, 2, device=pos.device, dtype=torch.float64) / dh))
    f = pos.double()[..., None] * inv
    f = torch.cat([f, f], -1)
    return f.cos().to(dtype), f.sin().to(dtype)


def rot(x, cos, sin):  # HF rotate_half; x [..., L, dh], cos/sin broadcastable [..., L, dh]
    xf = x.to(cos.dtype)
    x1, x2 = xf[..., : x.shape[-1] // 2], xf[..., x.shape[-1] // 2:]
    return (xf * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


class Layer(nn.Module):
    def __init__(self, c: QwenEngramConfig):
        super().__init__()
        D, H, KV, dh = c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.H, self.KV, self.dh = H, KV, dh
        self.input_layernorm = RMSNorm(D, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(D, c.rms_norm_eps)
        self.q_proj = nn.Linear(D, H * dh, bias=True)
        self.k_proj = nn.Linear(D, KV * dh, bias=True)
        self.v_proj = nn.Linear(D, KV * dh, bias=True)
        self.o_proj = nn.Linear(H * dh, D, bias=False)
        self.gate_proj = nn.Linear(D, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(D, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, D, bias=False)

    def qkv(self, x):
        """x [..., L, D] (уже нормирован) -> q [..., H, L, dh], k,v [..., KV, L, dh] (без RoPE)"""
        sh = x.shape[:-1]
        q = self.q_proj(x).view(*sh, self.H, self.dh).transpose(-2, -3)
        k = self.k_proj(x).view(*sh, self.KV, self.dh).transpose(-2, -3)
        v = self.v_proj(x).view(*sh, self.KV, self.dh).transpose(-2, -3)
        return q, k, v

    def kv_of(self, h):
        """Ключи/значения псевдотокенов из скрытых состояний h [..., S, D]."""
        _, k, v = self.qkv(self.input_layernorm(h))
        return k, v

    def mlp(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def gqa(t, rep):  # [..., KV, L, dh] -> [..., KV*rep, L, dh]
    return t.repeat_interleave(rep, dim=-3) if rep > 1 else t


# ----------------------------------------------------------------------------
class Writer(nn.Module):
    """M слотов на чанк = внимательный пулинг скрытых состояний слоя W (init: среднее по сегментам)."""

    def __init__(self, c: QwenEngramConfig):
        super().__init__()
        D, C, M = c.hidden_size, c.chunk, c.slots
        self.norm = RMSNorm(D, c.rms_norm_eps)
        self.q = nn.Parameter(torch.zeros(M, D))
        seg = torch.arange(C) * M // C
        self.seg_bias = nn.Parameter(torch.where(seg[None, :] == torch.arange(M)[:, None], 0.0, -8.0))

    def forward(self, h):  # h [..., C, D] -> [..., M, D]
        s = torch.einsum("md,...cd->...mc", self.q, self.norm(h).float()) / math.sqrt(h.shape[-1])
        a = torch.softmax(s + self.seg_bias, -1).to(h.dtype)
        return a @ h


class Router(nn.Module):
    def __init__(self, c: QwenEngramConfig):
        super().__init__()
        D = c.hidden_size
        self.norm = RMSNorm(D, c.rms_norm_eps)
        P = torch.linalg.qr(torch.randn(D, c.d_sig, generator=torch.Generator().manual_seed(0)))[0]
        self.q = nn.Linear(D, c.d_sig, bias=False)
        self.s = nn.Linear(D, c.d_sig, bias=False)
        with torch.no_grad():  # init: общая случайная ортогональная проекция = косинус скрытых состояний
            self.q.weight.copy_(P.T); self.s.weight.copy_(P.T)
        self.log_tau = nn.Parameter(torch.tensor(math.log(20.0)))

    def query(self, h):
        return F.normalize(self.q(self.norm(h)).float(), dim=-1)

    def sig(self, z):  # z [..., M, D]
        return F.normalize(self.s(self.norm(z.mean(-2))).float(), dim=-1)


# ----------------------------------------------------------------------------
class QwenEngram(nn.Module):
    def __init__(self, c: QwenEngramConfig):
        super().__init__()
        self.c = c
        D = c.hidden_size
        self.embed_tokens = nn.Embedding(c.vocab_size, D)
        self.layers = nn.ModuleList([Layer(c) for _ in range(c.num_hidden_layers)])
        self.norm = RMSNorm(D, c.rms_norm_eps)
        self.lm_head = None if c.tie_word_embeddings else nn.Linear(D, c.vocab_size, bias=False)
        # --- новые обучаемые модули ---
        self.writer = Writer(c)
        self.router = Router(c)
        self.adapters = nn.ModuleDict({str(l): nn.Linear(D, D, bias=False)
                                       for l in range(c.write_layer, c.num_hidden_layers)})
        with torch.no_grad():
            for a in self.adapters.values():
                a.weight.copy_(torch.eye(D))

    # ------------------------------------------------------------- weights
    def base_parameters(self):
        new = {id(p) for m in (self.writer, self.router, self.adapters) for p in m.parameters()}
        return [p for p in self.parameters() if id(p) not in new]

    def new_parameters(self):
        return [p for m in (self.writer, self.router, self.adapters) for p in m.parameters()]

    @classmethod
    def from_pretrained(cls, path, dtype=torch.bfloat16, **kw):
        from safetensors.torch import load_file
        hf = json.load(open(os.path.join(path, "config.json")))
        c = QwenEngramConfig.from_hf(hf, **kw)
        m = cls(c)
        sd = {}
        for fn in sorted(os.listdir(path)):
            if fn.endswith(".safetensors"):
                sd.update(load_file(os.path.join(path, fn)))
        ren = {}
        for k, v in sd.items():
            k2 = k.replace("model.", "", 1) if k.startswith("model.") else k
            k2 = k2.replace("self_attn.", "").replace("mlp.", "")
            ren[k2] = v
        missing, unexpected = m.load_state_dict(ren, strict=False)
        missing = [k for k in missing if not k.startswith(("writer", "router", "adapters"))]
        assert not missing and not unexpected, (missing, unexpected)
        m = m.to(dtype)
        m.writer.float(); m.router.float(); m.adapters.float()  # новые модули учатся в fp32
        for p in m.base_parameters():
            p.requires_grad_(False)
        return m

    def logits(self, x):
        x = self.norm(x)
        return x @ self.embed_tokens.weight.T if self.lm_head is None else self.lm_head(x)

    # ------------------------------------------------- исходная модель (учитель)
    def forward_plain(self, ids, pos=None, key_mask=None, keep_last=0, return_logits=True, return_hidden=False,
                      local_below=0):
        """
        local_below>0 (диагностика): слои < local_below видят только окно Engram (sinks + пред. и
        текущий чанк), остальные — весь контекст. Показывает, сколько теряется от «слепых» нижних слоёв.
        Обычный causal-трансформер (как в HF). ids [N,L], pos [N,L].
        key_mask [N,L] bool: какие позиции можно видеть (для паддинга).
        keep_last>0: вернуть K(с RoPE)/V последних keep_last позиций каждого слоя.
        """
        c = self.c
        N, L = ids.shape
        if pos is None:
            pos = torch.arange(L, device=ids.device)[None].expand(N, L)
        x = self.embed_tokens(ids)
        cos, sin = rope_cs(pos, c.head_dim, c.rope_theta, x.dtype)  # [N,L,dh]
        cos, sin = cos[:, None], sin[:, None]
        mask = None
        if key_mask is not None:
            causal = torch.ones(L, L, dtype=torch.bool, device=ids.device).tril()
            mask = (causal[None] & key_mask[:, None, :])[:, None]  # [N,1,L,L]
            mask = mask | torch.eye(L, dtype=torch.bool, device=ids.device)[None, None]
        lmask = None
        if local_below:
            assert key_mask is None
            i = torch.arange(L, device=ids.device)
            ci = i // c.chunk
            lmask = (i[None, :] <= i[:, None]) & ((i[None, :] < c.sinks) | (ci[None, :] >= ci[:, None] - 1))
            lmask = lmask[None, None]
        kvs = []
        rep = c.num_attention_heads // c.num_key_value_heads
        for li, layer in enumerate(self.layers):
            q, k, v = layer.qkv(layer.input_layernorm(x))
            q, k = rot(q, cos, sin), rot(k, cos, sin)
            if keep_last:
                kvs.append((k[..., -keep_last:, :], v[..., -keep_last:, :]))
            if lmask is not None and li < local_below:
                y = F.scaled_dot_product_attention(q, gqa(k, rep), gqa(v, rep), attn_mask=lmask)
            elif mask is None:
                y = F.scaled_dot_product_attention(q, gqa(k, rep), gqa(v, rep), is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, gqa(k, rep), gqa(v, rep), attn_mask=mask)
            x = x + layer.o_proj(y.transpose(1, 2).reshape(N, L, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        if return_hidden:
            return self.norm(x), kvs
        return (self.logits(x) if return_logits else None), kvs

    # ---------------------------------------------------------- перечитывание
    def reread_inputs(self, ids_prev, ids_cur, sink_ids, chunk_idx, virtual=False):
        """
        Построить последовательности [sinks, чанк i-1, чанк i] для пересчёта K/V чанков i.
        ids_prev/ids_cur [N,C], sink_ids [N,S], chunk_idx [N] (номер чанка i).
        Для i<=1 sinks уже внутри чанка 0 — маскируются; для i=0 маскируется и "чанк i-1".
        virtual=True: чанки i>=2 пересчитываются на позициях чанка 2 (как в начале документа),
        иначе на длинном контексте расстояние до sinks выходит за обучение модели (32k).
        K чанка тогда лежат на позициях 2C..3C-1; к окну их сдвигает _q_compact.
        """
        c = self.c
        C, S = c.chunk, c.sinks
        N = ids_cur.shape[0]
        dev = ids_cur.device
        seq = torch.cat([sink_ids, ids_prev, ids_cur], 1)
        i = chunk_idx[:, None]
        if virtual:
            i = torch.where(i >= 2, torch.full_like(i, 2), i)
        pos = torch.cat([torch.arange(S, device=dev)[None].expand(N, S),
                         (i - 1) * C + torch.arange(C, device=dev)[None],
                         i * C + torch.arange(C, device=dev)[None]], 1).clamp_min(0)
        km = torch.ones(N, S + 2 * C, dtype=torch.bool, device=dev)
        km[:, :S] &= (chunk_idx >= 2)[:, None]
        km[:, S:S + C] &= (chunk_idx >= 1)[:, None]
        return seq, pos, km

    @torch.no_grad()
    def reread_kv(self, seq, pos, km):
        """-> список по слоям (K [N,KV,C,dh] с RoPE на настоящих позициях, V [N,KV,C,dh])."""
        _, kvs = self.forward_plain(seq, pos, km, keep_last=self.c.chunk, return_logits=False)
        return kvs

    # ---------------------------------------------------------- роутинг
    def route(self, q, sig, n_valid):
        """q [B,J,ds], sig [B,I,ds]; n_valid [J]: кандидаты i < n_valid[j]. -> idx, logp [B,J,k]"""
        logit = torch.einsum("bjd,bid->bji", q, sig) * self.router.log_tau.exp().float()
        I = sig.shape[1]
        valid = torch.arange(I, device=sig.device)[None, :] < n_valid[:, None]  # [J,I]
        logit = logit.masked_fill(~valid, NEG)
        has = valid.any(-1)
        logp = torch.log_softmax(torch.where(has[:, None], logit, torch.zeros_like(logit)), -1)
        logp = logp.masked_fill(~valid, NEG)
        val, idx = logp.topk(min(self.c.top_k, I), -1)
        return idx, val

    def mem_bias(self, logp):
        """log p выбранных [.., k] -> смещение внимания на их слоты (невыбранные/невалидные: -inf)."""
        mode = self.c.mem_bias
        if mode == "logp":
            return logp
        fin = torch.isfinite(logp)
        if mode == "zero":
            return torch.where(fin, torch.zeros_like(logp), logp)
        lse = torch.logsumexp(logp, -1, keepdim=True)
        return torch.where(fin, logp - torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse)), logp)

    # ------------------------------------------------------- engram-внимание
    def _attend(self, layer, q, parts, rep):
        """q [N,H,Lq,dh]; parts: список (K [N,KV,L,dh], V, bias [N,Lq|1,L] float). -> [N,H,Lq,dh]"""
        K = torch.cat([p[0] for p in parts], -2)
        V = torch.cat([p[1] for p in parts], -2)
        Lq = q.shape[-2]
        B = torch.cat([p[2].expand(-1, Lq, -1) for p in parts], -1)[:, None].to(q.dtype)
        return F.scaled_dot_product_attention(q, gqa(K, rep), gqa(V, rep), attn_mask=B)

    def mem_kv(self, l, z, vpos):
        """z [N,S,D] латенты -> K (RoPE на виртуальной позиции vpos [N]), V  [N,KV,S,dh]"""
        layer = self.layers[l]
        a = self.adapters[str(l)]
        k, v = layer.kv_of(a(z.to(a.weight.dtype)).to(z.dtype))
        cos, sin = rope_cs(vpos[:, None].expand(-1, k.shape[-2]), self.c.head_dim, self.c.rope_theta, k.dtype)
        return rot(k, cos[:, None], sin[:, None]), v

    @torch.no_grad()
    def reread_joint(self, ids, sets, virtual=False):
        """
        Совместное перечитывание (B=1): для каждого набора чанков (отсортированных) — одна
        последовательность [sinks, i1-1, i1, i2-1, i2, ...] на настоящих позициях с causal-маской,
        так что поздний чанк видит ранние выбранные (связи между фактами). -> по слоям K,V [U,KV,R*C,dh].
        """
        c = self.c
        C, S = c.chunk, c.sinks
        nC = ids.shape[1] // C
        seqs, poss, sel, bases = [], [], [], []
        for st in sets:
            union = sorted({j for i in st for j in (i - 1, i) if 0 <= j < nC})
            tok, pos = ([], []) if 0 in union else (ids[0, :S].tolist(), list(range(S)))
            where, base = {}, {}
            cur = 0 if 0 in union else C        # virtual: чанки подряд с начала документа
            for j in union:
                where[j] = len(tok)
                tok += ids[0, j * C:(j + 1) * C].tolist()
                base[j] = cur if virtual else j * C
                pos += list(range(base[j], base[j] + C))
                cur += C
            seqs.append(tok); poss.append(pos)
            sel.append([where[i] + t for i in st for t in range(C)])
            bases.append([base[i] for i in st])
        self.last_joint_bases = bases                                        # позиции K выбранных чанков
        Lm = max(map(len, seqs))
        dev = ids.device
        U = len(sets)
        seq = torch.zeros(U, Lm, dtype=torch.long, device=dev)
        pp = torch.zeros(U, Lm, dtype=torch.long, device=dev)
        km = torch.zeros(U, Lm, dtype=torch.bool, device=dev)
        for u, (t, p_) in enumerate(zip(seqs, poss)):
            seq[u, :len(t)] = torch.tensor(t, device=dev)
            pp[u, :len(p_)] = torch.tensor(p_, device=dev)
            km[u, :len(t)] = True
        si = torch.tensor(sel, device=dev)                                   # [U, R*C]
        out = None
        mb = max(1, (8 * 1024) // Lm)                                        # наборов за проход (память)
        for u0 in range(0, U, mb):
            _, kvs = self.forward_plain(seq[u0:u0 + mb], pp[u0:u0 + mb], km[u0:u0 + mb], keep_last=Lm, return_logits=False)
            gi = si[u0:u0 + mb, None, :, None]
            part = [(torch.gather(k, 2, gi.expand(-1, k.shape[1], -1, k.shape[-1])),
                     torch.gather(v, 2, gi.expand(-1, v.shape[1], -1, v.shape[-1]))) for k, v in kvs]
            out = part if out is None else [(torch.cat([a[0], b[0]]), torch.cat([a[1], b[1]])) for a, b in zip(out, part)]
        return out

    def reread_all(self, ids):
        """K/V каждого чанка, пересчитанные замороженной моделью: по слоям [B,nC,KV,C,dh]."""
        c = self.c
        B, T = ids.shape
        C, S = c.chunk, c.sinks
        nC = T // C
        chunks = ids.view(B, nC, C)
        src = torch.arange(nC, device=ids.device)[None].expand(B, nC)
        prev = torch.cat([chunks[:, :1], chunks[:, :-1]], 1)
        sinks = ids[:, :S][:, None].expand(B, nC, S)
        seq, pp, km = self.reread_inputs(prev.reshape(-1, C), chunks.reshape(-1, C),
                                         sinks.reshape(-1, S), src.reshape(-1))
        kvs = self.reread_kv(seq, pp, km)
        return [(k.view(B, nC, *k.shape[1:]), v.view(B, nC, *v.shape[1:])) for k, v in kvs]

    def forward(self, ids, return_aux=False, return_hidden=False, checkpoint=False, route_override=None):
        """
        route_override(qr [B,G,ds], sig [B,nC,ds], n_valid [G]) -> (idx, logp) [B',G,k]: свой выбор
        памяти (семплирование для GRPO, оракул). B' может быть кратно B: копии последовательности
        с разной памятью считаются одним батчем (нижние слои и перечитывание — один раз).
        Параллельный engram-forward (обучение/оценка). ids [B,T], T кратно chunk.
        Роутинг на уровне блоков из route_every токенов: блок g выбирает память по скрытому
        состоянию последнего токена блока g-1; кандидаты — чанки <= (чанк блока) - 2.
        """
        c = self.c
        B, T = ids.shape
        C, S, W, M = c.chunk, c.sinks, c.write_layer, c.slots
        Rb = c.route_every or C
        assert T % C == 0 and C % Rb == 0
        nC, nb = T // C, C // Rb
        G = nC * nb
        dev = ids.device
        pos = torch.arange(T, device=dev)
        x = self.embed_tokens(ids)
        cos, sin = rope_cs(pos, c.head_dim, c.rope_theta, x.dtype)
        cosc, sinc = cos.view(nC, C, -1)[None, None], sin.view(nC, C, -1)[None, None]

        i = torch.arange(C, device=dev)[:, None]
        j = torch.arange(2 * C, device=dev)[None, :]
        lm = torch.zeros(nC, C, 2 * C, device=dev)
        lm.masked_fill_(~((j < C) | ((j - C) <= i))[None], NEG)
        lm[0, :, :C] = NEG
        lmb = lm.view(nC, nb, Rb, 2 * C).reshape(G, Rb, 2 * C)
        sink_b = torch.zeros(nC, 1, S, device=dev)
        sink_b[:2] = NEG  # для чанков 0,1 sinks уже в окне
        sink_b = sink_b.repeat_interleave(nb, 0)  # [G,1,S]

        mem = None
        aux = {}
        for l in range(len(self.layers)):
            if l == W and c.top_k > 0:
                hc = x.view(B, nC, C, -1)
                z = self.writer(hc)                               # [B,nC,M,D]
                sig = self.router.sig(z)                          # [B,nC,ds]
                hb = x.view(B, G, Rb, -1)[:, :, -1]               # последний токен каждого блока
                qr = self.router.query(torch.cat([hb[:, :1] * 0, hb[:, :-1]], 1))
                blk_chunk = torch.arange(G, device=dev) // nb
                n_valid = (blk_chunk - 1).clamp_min(0)
                if route_override is None:
                    idx, logp = self.route(qr, sig, n_valid)      # [B,G,k]
                else:
                    idx, logp = route_override(qr, sig, n_valid)
                logp = self.mem_bias(logp)
                k_ = idx.shape[-1]
                R = min(c.reread_k, k_)
                joint = getattr(self, "joint_reread", False) and R > 0
                if joint:   # совместное перечитывание: первые R чанков блока — по возрастанию номера
                    assert B == 1 and idx.shape[0] == 1
                    srt, order = idx[..., :R].sort(-1)
                    idx = torch.cat([srt, idx[..., R:]], -1)
                    logp = torch.cat([torch.gather(logp[..., :R], -1, order), logp[..., R:]], -1)
                    rows = [tuple(r) for r in srt[0].tolist()]
                    uniq = list(dict.fromkeys(rows))
                    inv = torch.tensor([uniq.index(r) for r in rows], device=dev)
                    kvj = self.reread_joint(ids, uniq)
                    rr = ("joint", [(k[inv], v[inv]) for k, v in kvj])         # по слоям [G,KV,R*C,dh]
                else:
                    rr = self.reread_all(ids) if R > 0 else None
                if idx.shape[0] != B:                             # копии с разной памятью
                    r_ = idx.shape[0] // B
                    x, z = x.repeat_interleave(r_, 0), z.repeat_interleave(r_, 0)
                    if rr is not None:
                        assert not joint
                        rr = [(k.repeat_interleave(r_, 0), v.repeat_interleave(r_, 0)) for k, v in rr]
                    B = idx.shape[0]
                g = idx.clamp_min(0)
                bidx = torch.arange(B, device=dev)[:, None, None]
                z_sel = z[bidx, g]                                # [B,G,k,M,D]
                mem = (z_sel, logp, rr, R, g)
                aux = dict(idx=idx, logp=logp)
            if checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(self._layer_fwd, l, x, mem, cosc, sinc, lmb, sink_b, use_reentrant=False)
            else:
                x = self._layer_fwd(l, x, mem, cosc, sinc, lmb, sink_b)
        out = self.norm(x) if return_hidden else self.logits(x)
        return (out, aux) if return_aux else out

    def _layer_fwd(self, l, x, mem, cosc, sinc, lmb, sink_b):
        c = self.c
        layer = self.layers[l]
        B, T, _ = x.shape
        C, S, W, M = c.chunk, c.sinks, c.write_layer, c.slots
        Rb = c.route_every or C
        nC, nb = T // C, C // Rb
        G = nC * nb
        N = B * G
        H, KV = c.num_attention_heads, c.num_key_value_heads
        rep = H // KV
        dev = x.device
        h = layer.input_layernorm(x)
        q, k, v = layer.qkv(h.view(B, nC, C, -1))                 # [B,nC,H|KV,C,dh]
        ct, st_ = cosc.transpose(1, 2), sinc.transpose(1, 2)
        q, k = rot(q, ct, st_), rot(k, ct, st_)
        kp = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1)
        vp = torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], 1)

        def per_block(t):  # [B,nC,...] -> [B*G,...] (повтор для каждого блока чанка)
            return t[:, :, None].expand(B, nC, nb, *t.shape[2:]).reshape(N, *t.shape[2:])

        qb = q.view(B, nC, H, nb, Rb, -1).permute(0, 1, 3, 2, 4, 5).reshape(N, H, Rb, -1)
        parts = [(per_block(k[:, :1, :, :S].expand(B, nC, -1, -1, -1)),
                  per_block(v[:, :1, :, :S].expand(B, nC, -1, -1, -1)),
                  sink_b[None].expand(B, -1, -1, -1).reshape(N, 1, S))]
        if mem is not None and l >= W:
            z_sel, logp, rr, R, g = mem
            kk = z_sel.shape[2]
            blk_chunk = torch.arange(G, device=dev) // nb
            vpos = blk_chunk * C - (c.mem_offset or C)
            if not getattr(self, "no_slots", False):            # диагностика: только перечитывание
                km_, vm_ = self.mem_kv(l, z_sel.reshape(N, kk * M, -1), vpos[None].expand(B, G).reshape(N))
                parts.append((km_, vm_, logp.repeat_interleave(M, -1).reshape(N, 1, kk * M)))
            if isinstance(rr, tuple) and rr[0] == "joint":
                rk, rv = rr[1][l]                                 # [N,KV,R*C,dh]
                parts.append((rk, rv, logp[..., :R].repeat_interleave(C, -1).reshape(N, 1, R * C)))
            elif rr is not None and R > 0:
                rk, rv = rr[l]                                    # [B,nC,KV,C,dh]
                bidx = torch.arange(B, device=dev)[:, None, None]
                gr = g[..., :R]
                rk = rk[bidx, gr].transpose(2, 3).reshape(N, KV, R * C, -1)  # [B,G,R,KV,C,dh] -> [N,KV,R*C,dh]
                rv = rv[bidx, gr].transpose(2, 3).reshape(N, KV, R * C, -1)
                parts.append((rk, rv, logp[..., :R].repeat_interleave(C, -1).reshape(N, 1, R * C)))
        parts.append((per_block(torch.cat([kp, k], 3)), per_block(torch.cat([vp, v], 3)),
                      lmb[None].expand(B, -1, -1, -1).reshape(N, Rb, 2 * C)))
        y = self._attend(layer, qb, parts, rep)                   # [N,H,Rb,dh]
        y = y.view(B, nC, nb, H, Rb, -1).permute(0, 1, 2, 4, 3, 5).reshape(B, T, -1)
        x = x + layer.o_proj(y)
        return x + layer.mlp(layer.post_attention_layernorm(x))

    # ------------------------------------------------------- обучение роутера по вниманию учителя
    @torch.no_grad()
    def teacher_chunk_attention(self, ids, layers, q_slice=256):
        """
        Доля внимания исходной модели (полное causal-внимание) на каждый чанк, для каждого блока
        route_every токенов: [B, G, nC]. Усреднение по головам, запросам блока и слоям `layers`.
        Позиции sink-токенов исключены (на них всегда большая доля, и они и так видны).
        """
        c = self.c
        B, T = ids.shape
        C, S = c.chunk, c.sinks
        Rb = c.route_every or C
        nC, G = T // C, T // Rb
        H, KV, dh = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        rep = H // KV
        pos = torch.arange(T, device=ids.device)
        x = self.embed_tokens(ids)
        cos, sin = rope_cs(pos, dh, c.rope_theta, x.dtype)
        mass = torch.zeros(B, G, nC, device=ids.device)
        for l, layer in enumerate(self.layers):
            q, k, v = layer.qkv(layer.input_layernorm(x))
            q, k = rot(q, cos, sin), rot(k, cos, sin)
            if l in layers:
                kk, vv = gqa(k, rep), gqa(v, rep)
                ys = []
                for s0 in range(0, T, q_slice):
                    qs = q[:, :, s0:s0 + q_slice]
                    sc = (qs.float() @ kk.float().transpose(-1, -2)) / math.sqrt(dh)   # [B,H,q,T]
                    qi = torch.arange(s0, s0 + qs.shape[2], device=ids.device)[:, None]
                    sc = sc.masked_fill(pos[None, :] > qi, NEG)
                    pr = torch.softmax(sc, -1)
                    ys.append((pr.to(vv.dtype) @ vv))
                    pm = pr.mean(1)                                                  # [B,q,T]
                    pm[..., :S] = 0
                    pc = pm.view(B, -1, nC, C).sum(-1)                               # [B,q,nC]
                    g0 = s0 // Rb
                    mass[:, g0:g0 + pc.shape[1] // Rb] += pc.view(B, -1, Rb, nC).mean(2)
                y = torch.cat(ys, 2)
            else:
                y = F.scaled_dot_product_attention(q, gqa(k, rep), gqa(v, rep), is_causal=True)
            x = x + layer.o_proj(y.transpose(1, 2).reshape(B, T, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return mass / len(layers)

    def router_blocks(self, ids):
        """log p роутера по чанкам-кандидатам для каждого блока: [B, G, nC] (-inf вне кандидатов)."""
        c = self.c
        B, T = ids.shape
        C, W = c.chunk, c.write_layer
        Rb = c.route_every or C
        nC, nb = T // C, C // Rb
        G = nC * nb
        dev = ids.device
        pos = torch.arange(T, device=dev)
        x = self.embed_tokens(ids)
        cos, sin = rope_cs(pos, c.head_dim, c.rope_theta, x.dtype)
        cosc, sinc = cos.view(nC, C, -1)[None, None], sin.view(nC, C, -1)[None, None]
        i = torch.arange(C, device=dev)[:, None]
        j = torch.arange(2 * C, device=dev)[None, :]
        lm = torch.zeros(nC, C, 2 * C, device=dev)
        lm.masked_fill_(~((j < C) | ((j - C) <= i))[None], NEG)
        lm[0, :, :C] = NEG
        lmb = lm.view(nC, nb, Rb, 2 * C).reshape(G, Rb, 2 * C)
        sink_b = torch.zeros(nC, 1, c.sinks, device=dev)
        sink_b[:2] = NEG
        sink_b = sink_b.repeat_interleave(nb, 0)
        with torch.no_grad():
            for l in range(W):
                x = self._layer_fwd(l, x, None, cosc, sinc, lmb, sink_b)
            z = self.writer(x.view(B, nC, C, -1))
            hb = x.view(B, G, Rb, -1)[:, :, -1]
            q_src = torch.cat([hb[:, :1] * 0, hb[:, :-1]], 1)
        sig = self.router.sig(z)
        qr = self.router.query(q_src)
        logit = torch.einsum("bgd,bid->bgi", qr, sig) * self.router.log_tau.exp().float()
        n_valid = ((torch.arange(G, device=dev) // nb) - 1).clamp_min(0)
        valid = torch.arange(nC, device=dev)[None, :] < n_valid[:, None]
        logit = logit.masked_fill(~valid, NEG)
        has = valid.any(-1)
        logp = torch.log_softmax(torch.where(has[:, None], logit, torch.zeros_like(logit)), -1)
        return logp.masked_fill(~valid, NEG), valid

    def save_engram(self, path):
        os.makedirs(path, exist_ok=True)
        sd = {k: v for k, v in self.state_dict().items() if k.startswith(("writer", "router", "adapters"))}
        torch.save(dict(state=sd, cfg=asdict(self.c)), os.path.join(path, "engram_adapter.pt"))

    def load_engram(self, path):
        ck = torch.load(os.path.join(path, "engram_adapter.pt"), map_location="cpu")
        missing, unexpected = self.load_state_dict(ck["state"], strict=False)
        assert not unexpected, unexpected


# ============================================================================
# Пошаговый инференс сконвертированной модели: состояние в VRAM не растёт с контекстом.
# ============================================================================
class QwenEngramStore:
    """Энграммы (M x D, fp16), сигнатуры (VRAM), id токенов чанков (int32) — device или disk."""

    def __init__(self, B, c: QwenEngramConfig, device, backend="device", path=None, capacity=4096):
        self.B, self.c, self.device, self.backend, self.n = B, c, device, backend, 0
        D, M, C = c.hidden_size, c.slots, c.chunk
        self.sig = torch.zeros(B, capacity, c.d_sig, device=device)
        if backend == "disk":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.z = np.lib.format.open_memmap(path + ".z.npy", "w+", np.float16, (B, capacity, M, D))
            self.ids = np.lib.format.open_memmap(path + ".ids.npy", "w+", np.int32, (B, capacity, C))
        else:
            self.z = torch.zeros(B, capacity, M, D, device=device, dtype=torch.float16)
            self.ids = torch.zeros(B, capacity, C, device=device, dtype=torch.int32)

    def append(self, z, sig, ids):
        i = self.n
        self.sig[:, i] = sig
        if self.backend == "disk":
            self.z[:, i] = z.detach().to("cpu", torch.float16).numpy()
            self.ids[:, i] = ids.to("cpu", torch.int32).numpy()
        else:
            self.z[:, i] = z.detach().half()
            self.ids[:, i] = ids.int()
        self.n += 1

    def get_z(self, idx):  # idx [B,k] -> [B,k,M,D]
        if self.backend == "disk":
            ii = idx.cpu().numpy()
            return torch.from_numpy(np.stack([self.z[b, ii[b]] for b in range(self.B)])).to(self.device)
        return torch.gather(self.z, 1, idx[..., None, None].expand(-1, -1, *self.z.shape[2:]))

    def get_ids(self, idx):  # idx [B,r] -> [B,r,C] int64
        if self.backend == "disk":
            ii = idx.cpu().numpy()
            return torch.from_numpy(np.stack([self.ids[b, ii[b]] for b in range(self.B)]).astype(np.int64)).to(self.device)
        return torch.gather(self.ids, 1, idx[..., None].expand(-1, -1, self.ids.shape[2])).long()

    def vram_bytes(self):
        b = self.sig[:, : self.n].numel() * 4
        if self.backend != "disk":
            b += self.z[:, : self.n].numel() * 2 + self.ids[:, : self.n].numel() * 4
        return b

    def stored_bytes(self):
        c = self.c
        return self.B * self.n * (c.slots * c.hidden_size * 2 + c.chunk * 4)


class KVChunkStore:
    """
    K/V чанков (слои >= write_layer) после префилла: при выборе роутером читаются, а не пересчитываются.
    where="ram" — в памяти хоста; "disk" — файл на SSD (pread/pwrite). cold=True: после записи
    сбросить страницы из кэша ОС, чтобы чтение действительно шло с диска (для честного замера).
    Хранится bf16 как int16 (без потерь). Размер чанка: (L-W) * 2 * KV * C * dh * 2 байт.
    """

    def __init__(self, c: QwenEngramConfig, where="disk", path=None, cold=False):
        self.c, self.where, self.cold = c, where, cold
        self.Lu = c.num_hidden_layers - c.write_layer
        self.shape = (self.Lu, 2, c.num_key_value_heads, c.chunk, c.head_dim)
        self.nel = int(np.prod(self.shape))
        self.nbytes = self.nel * 2
        self.n = 0
        self.t_read = 0.0
        self.bytes_read = 0
        if where == "disk":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        else:
            self.mem = []

    def append(self, kvs):
        """kvs: по слоям W..L-1 (K [1,KV,C,dh], V) bf16."""
        t = torch.stack([torch.stack([k[0], v[0]]) for k, v in kvs])          # [Lu,2,KV,C,dh]
        a = t.to(torch.bfloat16).view(torch.int16).cpu().numpy()
        if self.where == "disk":
            os.pwrite(self.fd, a.tobytes(), self.n * self.nbytes)
            if self.cold:
                os.fdatasync(self.fd)
                os.posix_fadvise(self.fd, self.n * self.nbytes, self.nbytes, os.POSIX_FADV_DONTNEED)
        else:
            self.mem.append(a.copy())
        self.n += 1

    def get(self, i, device):
        t0 = time.perf_counter()
        if self.where == "disk":
            a = np.frombuffer(bytearray(os.pread(self.fd, self.nbytes, i * self.nbytes)), dtype=np.int16).reshape(self.shape)
            if self.cold:
                os.posix_fadvise(self.fd, i * self.nbytes, self.nbytes, os.POSIX_FADV_DONTNEED)
        else:
            a = self.mem[i]
        t = torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=False).view(torch.bfloat16)
        self.t_read += time.perf_counter() - t0
        self.bytes_read += self.nbytes
        return t                                                              # [Lu,2,KV,C,dh]

    def stored_bytes(self):
        return self.n * self.nbytes


class QwenEngramState:
    def __init__(self, model: QwenEngram, B, device, backend="device", path=None, capacity=4096, rr_cache=8,
                 kv_store=None, kv_path=None, kv_cold=False):
        self.m, self.c, self.B = model, model.c, B
        self.pos = 0
        L = model.c.num_hidden_layers
        self.cache = [dict() for _ in range(L)]
        self.wbuf, self.tbuf = [], []
        self.sink_ids = None
        self.cur_mem = None
        self.pending = None
        self.last_hw = None
        self.store = QwenEngramStore(B, model.c, device, backend, path, capacity)
        from collections import OrderedDict
        self.rr = OrderedDict()        # LRU перечитанных чанков (B == 1): chunk -> [(k, v)] по слоям
        self.rr_cap = rr_cache
        self.n_reread = 0              # сколько чанков реально пересчитано (или загружено)
        self.t_reread = 0.0            # время на пересчёт/загрузку
        # kv_store: None — перечитывание пересчётом; "ram"/"disk" — K/V чанков из префилла
        self.kv = KVChunkStore(model.c, kv_store, kv_path, kv_cold) if kv_store else None
        assert self.kv is None or B == 1
        # выбор памяти при генерации (по одному токену):
        #   lag   — роутер по последнему токену предыдущего блока (как в обучении)
        #   token — роутер по текущему токену (на слое W, до верхних слоёв)
        #   quest — без роутера: каждый слой >= W выбирает чанки своими запросами внимания
        #           по сводкам ключей чанков (поэлементные min/max, как в Quest); нужен kv_store
        #   oracle — как token, но чанки self.forced ставятся первыми
        self.route_mode = "lag"
        self.forced = []
        self.ksum = []                 # по чанкам: [Lu, KV, 2, dh] (max, min ключей чанка)
        self._ksum_t = None

    def vram_state_bytes(self):
        b = 0
        for cc in self.cache:
            for t in cc.values():
                b += t.numel() * t.element_size()
        if self.cur_mem:
            for mm in self.cur_mem:
                if mm is not None:
                    for t in mm:
                        b += t.numel() * t.element_size()
        for kvs in self.rr.values():
            for kv in kvs:
                if kv is not None:
                    b += (kv[0].numel() + kv[1].numel()) * kv[0].element_size()
        return b + self.store.vram_bytes()


def _q_reread(st: QwenEngramState, src):
    """K/V чанков src [B,R] по слоям: [B, KV, R*C, dh]. Для B == 1 — через LRU-кэш."""
    m, c = st.m, st.c
    B, R = src.shape
    C, S = c.chunk, c.sinks

    def compute(ids_src):  # [B', R'] -> по слоям [B'*R', KV, C, dh]
        Bp, Rp = ids_src.shape
        cur = st.store.get_ids(ids_src)
        prev = st.store.get_ids((ids_src - 1).clamp_min(0))
        sinks = st.sink_ids[:Bp, None].expand(Bp, Rp, S)
        seq, pp, km = m.reread_inputs(prev.reshape(-1, C), cur.reshape(-1, C), sinks.reshape(-1, S), ids_src.reshape(-1),
                                      virtual=getattr(st, "compact", False))
        st.n_reread += Bp * Rp
        return m.reread_kv(seq, pp, km)

    if B != 1:
        kvs = compute(src)
        return [(k.view(B, R, *k.shape[1:]).transpose(1, 2).reshape(B, k.shape[1], R * C, -1),
                 v.view(B, R, *v.shape[1:]).transpose(1, 2).reshape(B, v.shape[1], R * C, -1)) for k, v in kvs]
    ids = src[0].tolist()
    miss = [i for i in ids if i not in st.rr]
    if miss:
        sync = torch.cuda.synchronize if src.is_cuda else (lambda: None)
        sync(); t0 = time.perf_counter()
        if st.kv is not None:      # загрузка K/V из префилла (слоям < W память не нужна)
            W = c.write_layer
            for i in miss:
                t = st.kv.get(i, src.device)
                st.rr[i] = [None] * W + [(t[l, 0][None], t[l, 1][None]) for l in range(t.shape[0])]
            st.n_reread += len(miss)
        else:
            kvs = compute(torch.tensor([miss], device=src.device))
            for r, i in enumerate(miss):
                st.rr[i] = [(k[r:r + 1], v[r:r + 1]) for k, v in kvs]
        sync(); st.t_reread += time.perf_counter() - t0
    for i in ids:
        st.rr.move_to_end(i)
    while len(st.rr) > max(st.rr_cap, R):
        st.rr.popitem(last=False)
    L = c.num_hidden_layers
    return [None if st.rr[ids[0]][l] is None else
            (torch.cat([st.rr[i][l][0] for i in ids], 2), torch.cat([st.rr[i][l][1] for i in ids], 2)) for l in range(L)]


def _q_compact(st: QwenEngramState, l, kind, k, j):
    """
    Уплотнение позиций (st.compact): ключи sink-токенов и перечитанных чанков поворачиваются RoPE
    на виртуальные позиции прямо перед окном: [sinks][чанки памяти][окно]. Расстояния до запроса
    остаются в пределах ~(R+2)·C при любой длине контекста (модель обучалась на 32k).
    kind: "sinks" (k [1,KV,S,dh] на позициях 0..S-1) или "mem" (k [1,KV,R*C,dh] чанков st.mem_chunks).
    """
    c = st.c
    C, S = c.chunk, c.sinks
    R = len(st.mem_chunks)
    win = (j - c.window_chunks + 1) * C                 # начало окна (самый ранний чанк окна)
    key = (l, kind, j, tuple(st.mem_chunks))
    sc = st.__dict__.setdefault("_shift_cache", {})
    if key in sc:
        return sc[key]
    if kind == "sinks":
        delta = torch.full((S,), win - R * C - S, device=k.device)
    else:
        delta = torch.cat([torch.full((C,), win - (R - r) * C - b, device=k.device)
                           for r, b in enumerate(st.mem_bases)])[:k.shape[2]]
    cos, sin = rope_cs(delta, c.head_dim, c.rope_theta, k.dtype)
    out = rot(k, cos[None, None], sin[None, None])
    if len(sc) > 4 * c.num_hidden_layers:
        sc.clear()
    sc[key] = out
    return out


def _q_reread_joint(st: QwenEngramState, src):
    """Совместное перечитывание набора чанков src [1,R] (отсортирован) по id токенов из хранилища.
    Кэш по набору: пересчёт только при смене набора. -> по слоям (K [1,KV,R*C,dh], V)."""
    m = st.m
    key = tuple(src[0].tolist())
    jc = st.__dict__.setdefault("jcache", OrderedDict())
    if key not in jc:
        sync = torch.cuda.synchronize if src.is_cuda else (lambda: None)
        sync(); t0 = time.perf_counter()
        ids = st.store.get_ids(torch.arange(st.store.n, device=src.device)[None]).reshape(1, -1)
        kvs = m.reread_joint(ids, [key], virtual=getattr(st, "compact", False))
        jc[key] = ([(k, v) for k, v in kvs], m.last_joint_bases[0])
        st.n_reread += 1
        sync(); st.t_reread += time.perf_counter() - t0
        while len(jc) > 4:
            jc.popitem(last=False)
    jc.move_to_end(key)
    st.mem_bases = jc[key][1]
    return jc[key][0]


@torch.no_grad()
def _q_begin_block(st: QwenEngramState, g):
    m, c = st.m, st.c
    st.cur_mem = None
    if st.pending is None or st.pending[0] != g:
        return
    _, idx, logp = st.pending
    st.pending = None
    B, M, C = st.B, c.slots, c.chunk
    joint = getattr(st, "joint", False) and c.reread_k > 0
    if joint:   # совместное перечитывание: первые R чанков — по возрастанию номера (как в forward)
        R0 = min(c.reread_k, idx.shape[1])
        srt, order = idx[:, :R0].sort(-1)
        idx = torch.cat([srt, idx[:, R0:]], 1)
        logp = torch.cat([torch.gather(logp[:, :R0], 1, order), logp[:, R0:]], 1)
    Rb = c.route_every or C
    k_ = idx.shape[1]
    dt = m.embed_tokens.weight.dtype
    z = st.store.get_z(idx).to(dt).reshape(B, k_ * M, -1)
    vpos = torch.full((B,), (g * Rb // C) * C - (c.mem_offset or C), device=z.device)
    R = min(c.reread_k, k_)
    if joint:
        rr = _q_reread_joint(st, idx[:, :R])
    else:
        rr = _q_reread(st, idx[:, :R]) if R > 0 else None
    st.mem_chunks = idx[0, :R].tolist() if (R > 0 and B == 1) else []   # порядок K перечитанных чанков
    if not joint:   # позиции, на которых посчитаны K перечитанных чанков (см. reread_inputs virtual)
        comp = getattr(st, "compact", False)
        st.mem_bases = [2 * C if (comp and i >= 2) else i * C for i in st.mem_chunks]
    st._shift_cache = {}
    mem = []
    for l in range(c.num_hidden_layers):
        if l < c.write_layer:
            mem.append(None); continue
        parts = []
        if not getattr(m, "no_slots", False):
            km_, vm_ = m.mem_kv(l, z, vpos)
            parts = [km_, vm_, logp.repeat_interleave(M, -1)[:, None]]
        if rr is not None:
            parts += [rr[l][0], rr[l][1], logp[:, :R].repeat_interleave(C, -1)[:, None]]
        mem.append(tuple(parts) if parts else None)
    st.cur_mem = mem


@torch.no_grad()
def _q_end_chunk(st: QwenEngramState, cidx):
    m, c = st.m, st.c
    S = c.sinks
    if st.kv is not None:
        st.kv.append([(st.cache[l]["kc"], st.cache[l]["vc"]) for l in range(c.write_layer, c.num_hidden_layers)])
        if st.B == 1:
            ks = torch.stack([st.cache[l]["kc"][0].float() for l in range(c.write_layer, c.num_hidden_layers)])  # [Lu,KV,C,dh]
            st.ksum.append(torch.stack([ks.amax(2), ks.amin(2)], 2))                                         # [Lu,KV,2,dh]
            st._ksum_t = None
    for cc in st.cache:
        if cidx == 0:
            cc["ks"], cc["vs"] = cc["kc"][:, :, :S].clone(), cc["vc"][:, :, :S].clone()
        kc, vc = cc.pop("kc"), cc.pop("vc")
        keep = (c.window_chunks - 1) * c.chunk                 # предыдущие чанки окна
        if "kp" in cc and keep > c.chunk:
            cc["kp"] = torch.cat([cc["kp"], kc], 2)[:, :, -keep:]
            cc["vp"] = torch.cat([cc["vp"], vc], 2)[:, :, -keep:]
        else:
            cc["kp"], cc["vp"] = kc, vc
    h = torch.cat(st.wbuf, 1)
    ids = torch.cat(st.tbuf, 1)
    st.wbuf, st.tbuf = [], []
    if cidx == 0:
        st.sink_ids = ids[:, :S]
    z = m.writer(h)                       # [B,M,D]
    st.store.append(z, m.router.sig(z), ids)


@torch.no_grad()
def _q_route(st: QwenEngramState, g):
    """Выбрать память для блока g по скрытому состоянию последнего токена блока g-1."""
    m, c = st.m, st.c
    C = c.chunk
    Rb = c.route_every or C
    j = g * Rb // C
    n_cand = j - c.window_chunks + 1      # кандидаты: чанки вне окна (<= j - window_chunks)
    if n_cand <= 0:
        return
    q = m.router.query(st.last_hw)[:, None]
    idx, logp = m.route(q, st.store.sig[:, :n_cand], torch.tensor([n_cand], device=q.device))
    st.pending = (g, idx[:, 0], m.mem_bias(logp[:, 0]))


@torch.no_grad()
def _q_token_route(st: QwenEngramState, h):
    """Режимы token/oracle: выбрать память для текущего токена по его скрытому состоянию на слое W."""
    m, c = st.m, st.c
    C = c.chunk
    Rb = c.route_every or C
    n_cand = st.pos // C - c.window_chunks + 1
    st.cur_mem = None
    if n_cand <= 0:
        return
    q = m.router.query(h)[:, None]
    idx, logp = m.route(q, st.store.sig[:, :n_cand], torch.tensor([n_cand], device=q.device))
    idx, logp = idx[:, 0], logp[:, 0]
    if st.route_mode == "oracle" and st.forced:
        f = [i for i in st.forced if i < n_cand]
        if f:
            I, L = idx[0].tolist(), logp[0].tolist()
            rest = [(i, l) for i, l in zip(I, L) if i not in f]
            new = ([(i, L[0]) for i in f] + rest)[:len(I)]
            idx = torch.tensor([[i for i, _ in new]], device=idx.device)
            logp = torch.tensor([[l for _, l in new]], device=logp.device, dtype=logp.dtype)
    g = st.pos // Rb
    st.pending = (g, idx, m.mem_bias(logp))
    _q_begin_block(st, g)


def _q_quest(st: QwenEngramState, l, q):
    """Режим quest: слой l выбирает reread_k чанков запросами q [1,H,1,dh] текущего токена по сводкам
    ключей (верхняя граница q·k по min/max) и читает их K/V из kv_store. -> (K, V, bias) или None."""
    m, c = st.m, st.c
    C = c.chunk
    n_cand = st.pos // C - c.window_chunks + 1
    if n_cand <= 0 or c.reread_k <= 0:
        return None
    if st._ksum_t is None or st._ksum_t.shape[0] != len(st.ksum):
        st._ksum_t = torch.stack(st.ksum)                                    # [n,Lu,KV,2,dh]
    li = l - c.write_layer
    ks = st._ksum_t[:n_cand, li]                                             # [n,KV,2,dh]
    rep = c.num_attention_heads // c.num_key_value_heads
    qh = q[0, :, -1].float()                                                 # [H,dh]
    kmax = ks[:, :, 0].repeat_interleave(rep, 1)                             # [n,H,dh]
    kmin = ks[:, :, 1].repeat_interleave(rep, 1)
    bound = torch.maximum(qh[None] * kmax, qh[None] * kmin).sum(-1)          # [n,H]
    imp = torch.softmax(bound / math.sqrt(c.head_dim), 0).mean(1)            # [n]
    R = min(c.reread_k, n_cand)
    sel = sorted(imp.topk(R).indices.tolist())
    st.quest_sel = sel
    kv = _q_reread(st, torch.tensor([sel], device=q.device))
    k, v = kv[l]
    return k, v, torch.zeros(1, 1, k.shape[2], device=q.device)


@torch.no_grad()
def qwen_step(st: QwenEngramState, tokens):
    """tokens [B,n] -> logits [B,n,V]. Префилл и генерация одним путём."""
    m, c = st.m, st.c
    C, S, W = c.chunk, c.sinks, c.write_layer
    Rb = c.route_every or C
    rep = c.num_attention_heads // c.num_key_value_heads
    outs, i, n = [], 0, tokens.shape[1]
    while i < n:
        icp = st.pos % C
        j = st.pos // C
        per_tok = st.route_mode != "lag"
        if st.pos % Rb == 0 and not per_tok:
            _q_begin_block(st, st.pos // Rb)
        take = 1 if per_tok else min(n - i, Rb - st.pos % Rb)
        seg = tokens[:, i:i + take]
        B = seg.shape[0]
        pos = torch.arange(st.pos, st.pos + take, device=seg.device)
        x = m.embed_tokens(seg)
        cos, sin = rope_cs(pos, c.head_dim, c.rope_theta, x.dtype)
        for l, layer in enumerate(m.layers):
            if l == W:
                st.wbuf.append(x)
                st.last_hw = x[:, -1]
                if st.route_mode in ("token", "oracle"):
                    _q_token_route(st, x[:, -1])
                elif st.route_mode == "quest":
                    st.cur_mem = None
            cc = st.cache[l]
            q, k, v = layer.qkv(layer.input_layernorm(x))
            q, k = rot(q, cos, sin), rot(k, cos, sin)
            cc["kc"] = k if "kc" not in cc else torch.cat([cc["kc"], k], 2)
            cc["vc"] = v if "vc" not in cc else torch.cat([cc["vc"], v], 2)
            parts = []
            wch = c.window_chunks
            comp = getattr(st, "compact", False) and B == 1 and j >= wch
            if j >= wch:                     # чанк 0 (с sinks) уже вышел из окна
                ks_ = _q_compact(st, l, "sinks", cc["ks"], j) if comp else cc["ks"]
                parts.append((ks_, cc["vs"], torch.zeros(B, 1, S, device=x.device)))
            mm = st.cur_mem[l] if st.cur_mem is not None else None
            if mm is not None:
                if len(mm) > 3:      # слоты (позиции уже виртуальные) + перечитанные чанки
                    parts.append((mm[0], mm[1], mm[2]))
                    rk_ = _q_compact(st, l, "mem", mm[3], j) if comp and st.mem_chunks else mm[3]
                    parts.append((rk_, mm[4], mm[5]))
                elif getattr(m, "no_slots", False) and st.mem_chunks:   # только перечитанные чанки
                    rk_ = _q_compact(st, l, "mem", mm[0], j) if comp else mm[0]
                    parts.append((rk_, mm[1], mm[2]))
                else:
                    parts.append((mm[0], mm[1], mm[2]))
            if st.route_mode == "quest" and l >= W:
                qm = _q_quest(st, l, q)
                if qm is not None:
                    parts.append(qm)
            Tc = cc["kc"].shape[2]
            qi = torch.arange(take, device=x.device)[:, None] + icp
            loc = torch.zeros(take, Tc, device=x.device).masked_fill(torch.arange(Tc, device=x.device)[None] > qi, NEG)
            if "kp" in cc:
                loc = torch.cat([torch.zeros(take, cc["kp"].shape[2], device=x.device), loc], 1)
                kl, vl = torch.cat([cc["kp"], cc["kc"]], 2), torch.cat([cc["vp"], cc["vc"]], 2)
            else:
                kl, vl = cc["kc"], cc["vc"]
            parts.append((kl, vl, loc[None].expand(B, -1, -1)))
            y = m._attend(layer, q, parts, rep)
            x = x + layer.o_proj(y.transpose(1, 2).reshape(B, take, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        st.tbuf.append(seg)
        outs.append(m.logits(x))
        st.pos += take
        i += take
        if st.pos % C == 0:
            _q_end_chunk(st, st.pos // C - 1)
        if st.pos % Rb == 0 and not per_tok:
            _q_route(st, st.pos // Rb)
    return torch.cat(outs, 1)


@torch.no_grad()
def qwen_generate(m, st, prompt, max_new, temperature=0.0, eos=None):
    logits = qwen_step(st, prompt)[:, -1]
    out = []
    for _ in range(max_new):
        if temperature <= 0:
            t = logits.argmax(-1, keepdim=True)
        else:
            t = torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1)
        out.append(t)
        if eos is not None and (t == eos).all():
            break
        logits = qwen_step(st, t)[:, -1]
    return torch.cat(out, 1)
