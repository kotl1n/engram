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
import json, math, os
from dataclasses import dataclass, asdict, field
import numpy as np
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
def rope_cs(pos, dh, theta, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, dh, 2, device=pos.device, dtype=torch.float32) / dh))
    f = pos.float()[..., None] * inv
    f = torch.cat([f, f], -1)
    return f.cos().to(dtype), f.sin().to(dtype)


def rot(x, cos, sin):  # HF rotate_half; x [..., L, dh], cos/sin broadcastable [..., L, dh]
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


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
    def forward_plain(self, ids, pos=None, key_mask=None, keep_last=0, return_logits=True, return_hidden=False):
        """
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
        kvs = []
        rep = c.num_attention_heads // c.num_key_value_heads
        for layer in self.layers:
            q, k, v = layer.qkv(layer.input_layernorm(x))
            q, k = rot(q, cos, sin), rot(k, cos, sin)
            if keep_last:
                kvs.append((k[..., -keep_last:, :], v[..., -keep_last:, :]))
            if mask is None:
                y = F.scaled_dot_product_attention(q, gqa(k, rep), gqa(v, rep), is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, gqa(k, rep), gqa(v, rep), attn_mask=mask)
            x = x + layer.o_proj(y.transpose(1, 2).reshape(N, L, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        if return_hidden:
            return self.norm(x), kvs
        return (self.logits(x) if return_logits else None), kvs

    # ---------------------------------------------------------- перечитывание
    def reread_inputs(self, ids_prev, ids_cur, sink_ids, chunk_idx):
        """
        Построить последовательности [sinks, чанк i-1, чанк i] для пересчёта K/V чанков i.
        ids_prev/ids_cur [N,C], sink_ids [N,S], chunk_idx [N] (номер чанка i).
        Для i<=1 sinks уже внутри чанка 0 — маскируются; для i=0 маскируется и "чанк i-1".
        """
        c = self.c
        C, S = c.chunk, c.sinks
        N = ids_cur.shape[0]
        dev = ids_cur.device
        seq = torch.cat([sink_ids, ids_prev, ids_cur], 1)
        i = chunk_idx[:, None]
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

    def forward(self, ids, return_aux=False, return_hidden=False, checkpoint=False):
        """Параллельный engram-forward (обучение/оценка). ids [B,T], T кратно chunk."""
        c = self.c
        B, T = ids.shape
        C, S, W, M = c.chunk, c.sinks, c.write_layer, c.slots
        assert T % C == 0
        nC = T // C
        dev = ids.device
        rep = c.num_attention_heads // c.num_key_value_heads
        pos = torch.arange(T, device=dev)
        x = self.embed_tokens(ids)
        cos, sin = rope_cs(pos, c.head_dim, c.rope_theta, x.dtype)
        cosc, sinc = cos.view(nC, C, -1)[None, None], sin.view(nC, C, -1)[None, None]

        # маски
        i = torch.arange(C, device=dev)[:, None]
        j = torch.arange(2 * C, device=dev)[None, :]
        lm = torch.zeros(nC, C, 2 * C, device=dev)
        lm.masked_fill_(~((j < C) | ((j - C) <= i))[None], NEG)
        lm[0, :, :C] = NEG
        sink_b = torch.zeros(nC, 1, S, device=dev)
        sink_b[:2] = NEG  # для чанков 0,1 sinks уже в окне

        mem = None
        aux = {}
        for l, layer in enumerate(self.layers):
            if l == W:
                hc = x.view(B, nC, C, -1)
                z = self.writer(hc)                              # [B,nC,M,D]
                sig = self.router.sig(z)                         # [B,nC,ds]
                q_src = torch.cat([hc[:, :1, -1] * 0, hc[:, :-1, -1]], 1)  # конец предыдущего чанка
                qr = self.router.query(q_src)
                n_valid = (torch.arange(nC, device=dev) - 1).clamp_min(0)  # кандидаты i <= j-2
                idx, logp = self.route(qr, sig, n_valid)          # [B,nC,k]
                k_ = idx.shape[-1]
                g = idx.clamp_min(0)
                z_sel = torch.gather(z[:, None].expand(B, nC, nC, M, z.shape[-1]), 2,
                                     g[..., None, None].expand(B, nC, k_, M, z.shape[-1]))
                R = min(c.reread_k, k_)
                rr = None
                if R > 0:  # перечитывание: пересчёт K/V замороженной моделью
                    chunks = ids.view(B, nC, C)
                    src = g[..., :R].reshape(B, -1)              # [B, nC*R]
                    bidx = torch.arange(B, device=dev)[:, None].expand_as(src)
                    cur = chunks[bidx, src]
                    prev = chunks[bidx, (src - 1).clamp_min(0)]
                    sinks = ids[:, :S][:, None].expand(B, src.shape[1], S)
                    seq, pp, km = self.reread_inputs(prev.reshape(-1, C), cur.reshape(-1, C),
                                                     sinks.reshape(-1, S), src.reshape(-1))
                    rr = self.reread_kv(seq, pp, km)            # по слоям: [B*nC*R, KV, C, dh]
                mem = (z_sel, logp, rr, R)
                aux = dict(idx=idx, logp=logp)

            if checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(self._layer_fwd, l, x, mem, cosc, sinc, lm, sink_b, use_reentrant=False)
            else:
                x = self._layer_fwd(l, x, mem, cosc, sinc, lm, sink_b)
        if return_hidden:
            out = self.norm(x)
        else:
            out = self.logits(x)
        return (out, aux) if return_aux else out

    def _layer_fwd(self, l, x, mem, cosc, sinc, lm, sink_b):
        c = self.c
        layer = self.layers[l]
        B, T, _ = x.shape
        C, S, W, M = c.chunk, c.sinks, c.write_layer, c.slots
        nC = T // C
        dev = x.device
        rep = c.num_attention_heads // c.num_key_value_heads
        if True:
            h = layer.input_layernorm(x)
            q, k, v = layer.qkv(h.view(B, nC, C, -1))           # [B,nC,H|KV,C,dh]
            q, k = rot(q, cosc.transpose(1, 2), sinc.transpose(1, 2)), rot(k, cosc.transpose(1, 2), sinc.transpose(1, 2))
            kp = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1)
            vp = torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], 1)
            N = B * nC
            parts = []
            ks = k[:, :1, :, :S].expand(B, nC, -1, -1, -1).reshape(N, c.num_key_value_heads, S, -1)
            vs = v[:, :1, :, :S].expand(B, nC, -1, -1, -1).reshape(N, c.num_key_value_heads, S, -1)
            parts.append((ks, vs, sink_b[None].expand(B, -1, -1, -1).reshape(N, 1, S)))
            if mem is not None and l >= W:
                z_sel, logp, rr, R = mem
                kk = z_sel.shape[2]
                vpos = (torch.arange(nC, device=dev) * C - (c.mem_offset or C))
                km_, vm_ = self.mem_kv(l, z_sel.reshape(N, kk * M, -1), vpos[None].expand(B, nC).reshape(N))
                parts.append((km_, vm_, logp.repeat_interleave(M, -1).reshape(N, 1, kk * M)))
                if rr is not None:
                    rk, rv = rr[l]
                    rk = rk.view(B, nC, R, c.num_key_value_heads, C, -1).transpose(2, 3).reshape(N, c.num_key_value_heads, R * C, -1)
                    rv = rv.view(B, nC, R, c.num_key_value_heads, C, -1).transpose(2, 3).reshape(N, c.num_key_value_heads, R * C, -1)
                    parts.append((rk, rv, logp[..., :R].repeat_interleave(C, -1).reshape(N, 1, R * C)))
            parts.append((torch.cat([kp, k], 3).reshape(N, c.num_key_value_heads, 2 * C, -1),
                          torch.cat([vp, v], 3).reshape(N, c.num_key_value_heads, 2 * C, -1),
                          lm[None].expand(B, -1, -1, -1).reshape(N, C, 2 * C)))
            y = self._attend(layer, q.reshape(N, c.num_attention_heads, C, -1), parts, rep)
            y = y.view(B, nC, c.num_attention_heads, C, -1).permute(0, 1, 3, 2, 4).reshape(B, T, -1)
            x = x + layer.o_proj(y)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x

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


class QwenEngramState:
    def __init__(self, model: QwenEngram, B, device, backend="device", path=None, capacity=4096):
        self.m, self.c, self.B = model, model.c, B
        self.pos = 0
        L = model.c.num_hidden_layers
        self.cache = [dict() for _ in range(L)]
        self.wbuf, self.tbuf = [], []
        self.sink_ids = None
        self.cur_mem = None
        self.pending = None
        self.store = QwenEngramStore(B, model.c, device, backend, path, capacity)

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
        return b + self.store.vram_bytes()


@torch.no_grad()
def _q_begin_chunk(st: QwenEngramState, j):
    m, c = st.m, st.c
    st.cur_mem = None
    if st.pending is None or st.pending[0] != j:
        return
    _, idx, logp = st.pending
    st.pending = None
    B, M, C = st.B, c.slots, c.chunk
    k_ = idx.shape[1]
    dt = m.embed_tokens.weight.dtype
    z = st.store.get_z(idx).to(dt).reshape(B, k_ * M, -1)
    vpos = torch.full((B,), j * C - (c.mem_offset or C), device=z.device)
    R = min(c.reread_k, k_)
    rr = None
    if R > 0:
        src = idx[:, :R]
        cur = st.store.get_ids(src)
        prev = st.store.get_ids((src - 1).clamp_min(0))
        sinks = st.sink_ids[:, None].expand(B, R, c.sinks)
        seq, pp, km = m.reread_inputs(prev.reshape(-1, C), cur.reshape(-1, C), sinks.reshape(-1, c.sinks), src.reshape(-1))
        rr = m.reread_kv(seq, pp, km)
    mem = []
    for l in range(c.num_hidden_layers):
        if l < c.write_layer:
            mem.append(None); continue
        km_, vm_ = m.mem_kv(l, z, vpos)
        bias = logp.repeat_interleave(M, -1)[:, None]
        parts = [km_, vm_, bias]
        if rr is not None:
            rk, rv = rr[l]
            KV = rk.shape[1]
            rk = rk.view(B, R, KV, C, -1).transpose(1, 2).reshape(B, KV, R * C, -1)
            rv = rv.view(B, R, KV, C, -1).transpose(1, 2).reshape(B, KV, R * C, -1)
            parts += [rk, rv, logp[:, :R].repeat_interleave(C, -1)[:, None]]
        mem.append(tuple(parts))
    st.cur_mem = mem


@torch.no_grad()
def _q_end_chunk(st: QwenEngramState, cidx):
    m, c = st.m, st.c
    S = c.sinks
    for l, cc in enumerate(st.cache):
        if cidx == 0:
            cc["ks"], cc["vs"] = cc["kc"][:, :, :S].clone(), cc["vc"][:, :, :S].clone()
        cc["kp"], cc["vp"] = cc.pop("kc"), cc.pop("vc")
    h = torch.cat(st.wbuf, 1)
    ids = torch.cat(st.tbuf, 1)
    st.wbuf, st.tbuf = [], []
    if cidx == 0:
        st.sink_ids = ids[:, :S]
    z = m.writer(h)                       # [B,M,D]
    sig = m.router.sig(z)
    st.store.append(z, sig, ids)
    j = cidx + 1
    n_cand = j - 1                        # кандидаты i <= j-2
    if n_cand <= 0:
        return
    q = m.router.query(h[:, -1])[:, None]
    idx, logp = m.route(q, st.store.sig[:, :n_cand], torch.tensor([n_cand], device=h.device))
    st.pending = (j, idx[:, 0], logp[:, 0])


@torch.no_grad()
def qwen_step(st: QwenEngramState, tokens):
    """tokens [B,n] -> logits [B,n,V]. Префилл и генерация одним путём."""
    m, c = st.m, st.c
    C, S, W = c.chunk, c.sinks, c.write_layer
    rep = c.num_attention_heads // c.num_key_value_heads
    outs, i, n = [], 0, tokens.shape[1]
    while i < n:
        icp = st.pos % C
        j = st.pos // C
        if icp == 0:
            _q_begin_chunk(st, j)
        take = min(n - i, C - icp)
        seg = tokens[:, i:i + take]
        B = seg.shape[0]
        pos = torch.arange(st.pos, st.pos + take, device=seg.device)
        x = m.embed_tokens(seg)
        cos, sin = rope_cs(pos, c.head_dim, c.rope_theta, x.dtype)
        for l, layer in enumerate(m.layers):
            if l == W:
                st.wbuf.append(x)
            cc = st.cache[l]
            q, k, v = layer.qkv(layer.input_layernorm(x))
            q, k = rot(q, cos, sin), rot(k, cos, sin)
            cc["kc"] = k if "kc" not in cc else torch.cat([cc["kc"], k], 2)
            cc["vc"] = v if "vc" not in cc else torch.cat([cc["vc"], v], 2)
            parts = []
            if j >= 2:
                parts.append((cc["ks"], cc["vs"], torch.zeros(B, 1, S, device=x.device)))
            mm = st.cur_mem[l] if st.cur_mem is not None else None
            if mm is not None:
                parts.append((mm[0], mm[1], mm[2]))
                if len(mm) > 3:
                    parts.append((mm[3], mm[4], mm[5]))
            Tc = cc["kc"].shape[2]
            qi = torch.arange(take, device=x.device)[:, None] + icp
            loc = torch.zeros(take, Tc, device=x.device).masked_fill(torch.arange(Tc, device=x.device)[None] > qi, NEG)
            if "kp" in cc:
                loc = torch.cat([torch.zeros(take, C, device=x.device), loc], 1)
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
