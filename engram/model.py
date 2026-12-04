"""
Engram Transformer.

Идея: вместо того чтобы хранить K/V каждого токена в каждом слое, модель
хранит контекст в трёх уровнях:

  1. Рабочая память (VRAM, O(1)): точные K/V только для последних 2C токенов
     (предыдущий чанк + текущий).
  2. Энграммы (RAM/SSD, O(N/C)): каждый завершённый чанк из C токенов
     сжимается обученным "писателем" в M латентных векторов размера d_latent.
     Одна энграмма общая для всех читающих слоёв — каждый слой разворачивает
     её в свои K/V своей проекцией. Пишется один раз, append-only.
  3. Индекс (VRAM, крошечный): одна сигнатура d_sig на чанк.

Чтение из памяти происходит НЕ на каждый токен и НЕ в каждом слое, а один раз
на чанк: роутер по запросу из конца предыдущего чанка выбирает top-k чанков,
их энграммы подгружаются одним пакетом (k*M*d_latent*2 байт, ~десятки КБ),
и весь следующий чанк (C токенов, все верхние слои) работает с ними.
Поэтому SSD-латентность амортизируется в C раз и (при route_lag=2)
полностью прячется за генерацией.

Слои разделены по глубине: нижние блоки [0, write_layer) только локальные —
их выход пишется в энграммы; верхние [write_layer, n_layer) читают память.
Благодаря этому обучение полностью параллельно по последовательности.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EngramConfig

_flex_cache = {}


def _local_block_mask(T, C, device, W=2):
    """Блочная маска окна для flex_attention: W-1 предыдущих чанков целиком + causal внутри текущего."""
    key = (T, C, str(device), W)
    if key not in _flex_cache:
        from torch.nn.attention.flex_attention import create_block_mask

        def mask_mod(b, h, q, kv):
            return (kv <= q) & (kv // C >= q // C - (W - 1))

        _flex_cache[key] = create_block_mask(mask_mod, None, None, T, T, device=device)   # блок 128 (требование ядра); маска точная по токенам
    return _flex_cache[key]


def _mem_block_mask(sel, C, T):
    """Блочная маска памяти по таблице выбора sel [B,nC,nC] (одна на проход, общая для всех слоёв)."""
    from torch.nn.attention.flex_attention import create_block_mask

    def mask_mod(b, h, qi, kv):
        return sel[b, qi // C, kv // C]

    return create_block_mask(mask_mod, sel.shape[0], None, T, T, device=sel.device)


def _flex_mem_kv(q, k, v, C, scale, bm, bias):
    """Точное перечитывание: запрос чанка j смотрит на все токены выбранных чанков (маска bm); к оценке
    добавляется bias[b,j,i] (log p роутера, через него идёт градиент в роутер). -> y, lse."""
    from torch.nn.attention.flex_attention import flex_attention

    def score_mod(score, b, h, qi, kv):
        return score + bias[b, qi // C, kv // C]

    return flex_attention(q, k, v, score_mod=score_mod, block_mask=bm, scale=scale, return_lse=True)


def _sel_block_mask(sel, C, T):
    """Маска выбранных чанков для каждого токена-запроса: sel [B,T,nC] (bool)."""
    from torch.nn.attention.flex_attention import create_block_mask

    def mask_mod(b, h, qi, kv):
        return sel[b, qi, kv // C]

    return create_block_mask(mask_mod, sel.shape[0], None, T, T, device=sel.device)


def _kvsel_block_mask(selr, selt, C, T):
    """kvsel: чанки роутера (selr [B,nC,nC], на чанк-запрос) ИЛИ добор по вниманию (selt [B,T,nC], на токен)."""
    from torch.nn.attention.flex_attention import create_block_mask

    def mask_mod(b, h, qi, kv):
        return selr[b, qi // C, kv // C] | selt[b, qi, kv // C]

    return create_block_mask(mask_mod, selr.shape[0], None, T, T, device=selr.device)


def _flex_local(q, k, v, C, scale, W=2):
    from torch.nn.attention.flex_attention import flex_attention
    bm = _local_block_mask(q.shape[2], C, q.device, W)
    return flex_attention(q, k, v, block_mask=bm, scale=scale, return_lse=True)

NEG_INF = float("-inf")


# ----------------------------------------------------------------------------
# RoPE
# ----------------------------------------------------------------------------
def rope_cos_sin(pos: torch.Tensor, dim: int, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim))
    f = pos.float()[:, None] * inv[None, :]
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    # x [..., T, D], cos/sin [T, D/2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos.to(x.dtype), sin.to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


# ----------------------------------------------------------------------------
# Блоки
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.d_model * cfg.mlp_mult
        self.fc = nn.Linear(cfg.d_model, 2 * h, bias=False)
        self.proj = nn.Linear(h, cfg.d_model, bias=False)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, dim=-1)
        return self.proj(F.silu(a) * b)


class Attention(nn.Module):
    def __init__(self, cfg: EngramConfig, reads_memory: bool):
        super().__init__()
        self.cfg = cfg
        self.H, self.dh = cfg.n_head, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.reads_memory = reads_memory
        if reads_memory and cfg.mem_mode == "sel" and cfg.sel_gate:
            self.cmp_gate = nn.Linear(cfg.d_model, cfg.n_head)      # гейт сжатой ветки по головам
        if reads_memory and cfg.mem_mode == "latent":
            # энграмма общая для всех слоёв; каждый слой разворачивает её сам
            self.mem_kv = nn.Linear(cfg.d_latent, 2 * cfg.d_model, bias=False)
            if cfg.reread_k > 0:
                # отдельная проекция для токенных слотов перечитанных чанков
                self.tok_kv = nn.Linear(cfg.d_latent, 2 * cfg.d_model, bias=False)

    def split(self, x):  # [B,T,D] -> [B,H,T,dh]
        B, T, _ = x.shape
        return x.view(B, T, self.H, self.dh).transpose(1, 2)

    def mem_project(self, lat, tokens=False):
        """lat [..., S, d_latent] -> k,v [..., H, S, dh]"""
        k, v = (self.tok_kv if tokens else self.mem_kv)(lat).chunk(2, dim=-1)
        sh = lat.shape[:-1] + (self.H, self.dh)
        k = k.view(sh).transpose(-2, -3)
        v = v.view(sh).transpose(-2, -3)
        return k, v

    # ------------------------------------------------------------------ train
    def forward_parallel(self, x, cos, sin, mem=None):
        """x [B,T,D], T кратно C.
        mem = (lat [B,nC,M,dl], idx [B,nC,K], bias [B,nC,K]
               [, tl [B,nC,C,dl], idx_r [B,nC,R], tok_bias [B,nC,R]]) или None.
        K/V памяти проецируются один раз на чанк (nC·M и nC·C строк), а уже потом выбираются по idx:
        раньше проекция шла по каждой выбранной копии (nC·K·M и nC·R·C строк) в каждом слое."""
        cfg = self.cfg
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self.split(q), self.split(k), self.split(v)
        q_r, k_r = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cfg.mode == "full":
            y = F.scaled_dot_product_attention(q_r, k_r, v, is_causal=True)
            return self.out(y.transpose(1, 2).reshape(B, T, D))

        C = cfg.chunk
        nC = T // C
        qc = q_r.view(B, self.H, nC, C, self.dh)
        kc = k_r.view(B, self.H, nC, C, self.dh)
        vc = v.view(B, self.H, nC, C, self.dh)
        kp = torch.cat([torch.zeros_like(kc[:, :, :1]), kc[:, :, :-1]], dim=2)
        vp = torch.cat([torch.zeros_like(vc[:, :, :1]), vc[:, :, :-1]], dim=2)
        kl = torch.cat([kp, kc], dim=3)  # [B,H,nC,2C,dh]
        vl = torch.cat([vp, vc], dim=3)

        scale = 1.0 / math.sqrt(self.dh)
        if cfg.attn_impl == "flex":
            if cfg.mem_mode == "sel":
                return self._forward_sel(q, k, q_r, k_r, v, B, T, D, C, nC, scale, x)
            if cfg.mem_mode in ("kv", "kvsel"):
                return self._forward_flex_kv(q, k, q_r, k_r, v, mem, B, T, D, C, nC, scale)
            return self._forward_flex(q, q_r, k_r, v, mem, B, T, D, C, nC, scale)
        lm = local_mask(nC, C, x.device, q.dtype)  # [nC,C,2C]

        def to4(t):  # [B,H,nC,L,d] -> [B*nC,H,L,d]
            return t.transpose(1, 2).reshape(B * nC, self.H, t.shape[3], t.shape[4])

        if self.reads_memory and mem is not None:
            lat, idx, bias = mem[0], mem[1], mem[2]  # [B,nC,M,dl], [B,nC,K], [B,nC,K]
            K, M = idx.shape[2], lat.shape[2]
            bi = torch.arange(B, device=x.device)[:, None, None]

            def proj_sel(lin, src, ix, n):  # src [B,nC,n,dl] -> k,v [B,nC,H,K'*n,dh]
                kv = lin(src)[bi, ix]                                   # [B,nC,K',n,2D]
                k_, v_ = kv.reshape(B, nC, -1, 2, self.H, self.dh).permute(3, 0, 1, 4, 2, 5)
                return k_, v_

            km, vm = proj_sel(self.mem_kv, lat, idx, M)
            b = bias.repeat_interleave(M, dim=-1)
            if len(mem) == 6:  # токенные слоты перечитанных чанков
                tl, ir, tb = mem[3], mem[4], mem[5]  # [B,nC,C,dl], [B,nC,R], [B,nC,R]
                kt, vt = proj_sel(self.tok_kv, tl, ir, C)
                km, vm = torch.cat([km, kt], -2), torch.cat([vm, vt], -2)
                b = torch.cat([b, tb.repeat_interleave(C, dim=-1)], -1)
            km, vm = km.transpose(1, 2), vm.transpose(1, 2)           # [B,H,nC,S,dh]
            # Одно fused-ядро на локальные ключи (с RoPE) и слоты памяти (без RoPE):
            # q' = [q_rot, q], k_loc' = [k_rot, 0], k_mem' = [0, k_mem]
            qn = q.view(B, self.H, nC, C, self.dh)
            Q = torch.cat([qc, qn], -1)
            Kl = torch.cat([kl, torch.zeros_like(kl)], -1)
            Km = torch.cat([torch.zeros_like(km), km], -1)
            Kall = torch.cat([Kl, Km], 3)
            Vall = torch.cat([vl, vm], 3)
            b = b.to(q.dtype)  # [B,nC,S]
            mask = torch.cat([lm[None].expand(B, -1, -1, -1),
                              b[:, :, None, :].expand(-1, -1, C, -1)], -1)  # [B,nC,C,2C+S]
            mask = mask.reshape(B * nC, 1, C, -1)
            y = F.scaled_dot_product_attention(to4(Q), to4(Kall), to4(Vall), attn_mask=mask, scale=scale)
        else:
            mask = lm[None].expand(B, -1, -1, -1).reshape(B * nC, 1, C, 2 * C)
            y = F.scaled_dot_product_attention(to4(qc), to4(kl), to4(vl), attn_mask=mask, scale=scale)
        y = y.view(B, nC, self.H, C, self.dh).transpose(1, 2)  # [B,H,nC,C,dh]

        y = y.reshape(B, self.H, T, self.dh).transpose(1, 2).reshape(B, T, D)
        return self.out(y)

    def _mem_kv(self, mem, B, nC, C, device):
        """K/V памяти [B,H,nC,S,dh] и смещения [B,nC,S] (см. forward_parallel)."""
        lat, idx, bias = mem[0], mem[1], mem[2]
        M = lat.shape[2]
        bi = torch.arange(B, device=device)[:, None, None]

        def proj_sel(lin, src, ix):
            kv = lin(src)[bi, ix]
            return kv.reshape(B, nC, -1, 2, self.H, self.dh).permute(3, 0, 4, 1, 2, 5)  # 2,B,H,nC,S,dh

        km, vm = proj_sel(self.mem_kv, lat, idx)
        b = bias.repeat_interleave(M, dim=-1)
        if len(mem) == 6:
            kt, vt = proj_sel(self.tok_kv, mem[3], mem[4])
            km, vm = torch.cat([km, kt], -2), torch.cat([vm, vt], -2)
            b = torch.cat([b, mem[5].repeat_interleave(C, dim=-1)], -1)
        return km, vm, b

    def _forward_sel(self, q, k, q_r, k_r, v, B, T, D, C, nC, scale, x=None):
        """mem_mode=sel: окно (RoPE) + точные K/V top-k чанков, выбранных по q·mean(K чанка) (сумма по
        головам, свой выбор у каждого токена и слоя) + сжатая ветка (средние K/V всех чанков вне окна).
        Три части — один softmax (слияние по logsumexp). Через сжатую ветку оценки выбора учатся от LM-loss."""
        from torch.nn.attention.flex_attention import flex_attention
        cfg = self.cfg
        W, K = cfg.window_chunks, cfg.top_k
        y1, lse1 = _flex_local(q_r, k_r, v, C, scale, W)
        if not self.reads_memory:
            return self.out(y1.transpose(1, 2).reshape(B, T, D))
        H, dh = self.H, self.dh
        kc = k.view(B, H, nC, C, dh).mean(3)                                  # [B,H,nC,dh]
        vc = v.view(B, H, nC, C, dh).mean(3)
        tq = torch.arange(T, device=q.device) // C
        cand = torch.arange(nC, device=q.device)[None, :] <= tq[:, None] - W  # [T,nC]
        sc = torch.einsum("bhtd,bhnd->bhtn", q, kc).float() * scale           # [B,H,T,nC]
        # сжатая ветка
        s3 = sc.masked_fill(~cand, NEG_INF)
        lse3 = torch.logsumexp(s3, -1)                                         # [B,H,T]
        ok3 = torch.isfinite(lse3)
        p3 = torch.exp(s3 - torch.where(ok3, lse3, 0.0)[..., None]).nan_to_num(0.0)
        y3 = torch.einsum("bhtn,bhnd->bhtd", p3.to(vc.dtype), vc)
        # выбор top-k по сумме оценок голов (без градиента: дискретный)
        with torch.no_grad():
            g = sc.sum(1).masked_fill(~cand, NEG_INF)                          # [B,T,nC]
            kk = min(K, nC)
            val, idx = g.topk(kk, -1)
            ok = torch.isfinite(val)
            gi = torch.where(ok, idx, nC)
            sel = torch.zeros(B, T, nC + 1, dtype=torch.bool, device=q.device).scatter(2, gi, ok)[..., :nC].contiguous()
        y2, lse2 = flex_attention(q, k, v, block_mask=_sel_block_mask(sel, C, T), scale=scale, return_lse=True)
        lse1, lse2 = lse1.float(), lse2.float()
        ok2 = torch.isfinite(lse2)
        neg = torch.full_like(lse1, -1e30)
        lse2 = torch.where(ok2, lse2, neg)
        lse3 = torch.where(ok3, lse3, neg)
        y2_f = torch.where(ok2[..., None], y2.float(), 0.0)      # NaN * 0 -> 0 для строк без выбранных чанков
        if cfg.sel_gate:
            # окно + выбранные чанки — один softmax; сжатая ветка — свой softmax, добавляется с гейтом
            lse = torch.logaddexp(lse1, lse2)
            y = y1.float() * torch.exp(lse1 - lse)[..., None] + y2_f * torch.exp(lse2 - lse)[..., None]
            gt = torch.sigmoid(self.cmp_gate(x).float()).transpose(1, 2)[..., None]       # [B,H,T,1]
            y = (y + gt * ok3[..., None] * y3.float()).to(y1.dtype)
            return self.out(y.transpose(1, 2).reshape(B, T, D))
        lse = torch.logsumexp(torch.stack([lse1, lse2, lse3]), 0)
        y = (y1.float() * torch.exp(lse1 - lse)[..., None] + y2_f * torch.exp(lse2 - lse)[..., None]
             + y3.float() * torch.exp(lse3 - lse)[..., None]).to(y1.dtype)
        return self.out(y.transpose(1, 2).reshape(B, T, D))

    @torch.no_grad()
    def _kvsel_step(self, q, ex):
        """Пошаговый добор kvsel (B=1). ex: kmean [1,H,nc,dh] средние K кандидатов (чанки 0..j-W), excl [nc]
        (выбраны роутером), kv — список (K,V) закрытых чанков слоя. -> (K [1,H,S,dh], V, маска [n,S]) или None."""
        kmean, excl, kv = ex["kmean"], ex["excl"], ex["kv"]
        C = self.cfg.chunk
        free = int((~excl).sum())
        k2 = min(self.cfg.sel_k, free)
        if k2 <= 0:
            return None
        g = torch.einsum("bhcd,bhnd->bcn", q.float(), kmean.float()).masked_fill(excl, NEG_INF)   # [1,n,nc]
        idx = g.topk(k2, -1).indices[0]                                                         # [n,k2]
        U = torch.unique(idx)                                                                   # отсортированы
        ke = torch.cat([kv[i][0] for i in U.tolist()], 2)
        ve = torch.cat([kv[i][1] for i in U.tolist()], 2)
        me = (idx[:, :, None] == U[None, None, :]).any(1).repeat_interleave(C, -1)            # [n,|U|*C]
        return ke, ve, me

    @torch.no_grad()
    def _kvsel_mask(self, q, k, selr, B, T, C, nC, scale):
        """Добор чанков для каждого токена по q·mean(K чанка) (сумма по головам), вне окна и вне выбора роутера."""
        W = self.cfg.window_chunks
        kc = k.view(B, self.H, nC, C, self.dh).mean(3)
        tq = torch.arange(T, device=q.device) // C
        cand = torch.arange(nC, device=q.device)[None, :] <= tq[:, None] - W          # [T,nC]
        g = torch.einsum("bhtd,bhnd->btn", q, kc).float()
        g = g.masked_fill(~cand, NEG_INF).masked_fill(selr[:, tq], NEG_INF)            # [B,T,nC]
        val, idx = g.topk(min(self.cfg.sel_k, nC), -1)
        ok = torch.isfinite(val)
        gi = torch.where(ok, idx, nC)
        selt = torch.zeros(B, T, nC + 1, dtype=torch.bool, device=q.device).scatter(2, gi, ok)[..., :nC].contiguous()
        return _kvsel_block_mask(selr, selt, C, T)

    def _forward_flex_kv(self, q, k, q_r, k_r, v, mem, B, T, D, C, nC, scale):
        """mem_mode=kv: окно (RoPE) + точные K/V выбранных чанков того же слоя (без RoPE, не зависит от
        длины), слияние по logsumexp."""
        y1, lse1 = _flex_local(q_r, k_r, v, C, scale, self.cfg.window_chunks)
        if not (self.reads_memory and mem is not None):
            return self.out(y1.transpose(1, 2).reshape(B, T, D))
        _, bm, biasT = mem
        if self.cfg.mem_mode == "kvsel":
            bm = self._kvsel_mask(q, k, bm, B, T, C, nC, scale)
        y2, lse2 = _flex_mem_kv(q, k, v, C, scale, bm, biasT)
        lse1, lse2 = lse1.float(), lse2.float()
        ok2 = torch.isfinite(lse2)
        lse2 = torch.where(ok2, lse2, torch.full_like(lse2, -1e30))   # строки без памяти
        lse = torch.logaddexp(lse1, lse2)
        w1, w2 = torch.exp(lse1 - lse)[..., None], torch.exp(lse2 - lse)[..., None]
        y = (y1.float() * w1 + torch.where(ok2[..., None], y2.float(), 0.0) * w2).to(y1.dtype)
        return self.out(y.transpose(1, 2).reshape(B, T, D))

    def _forward_flex(self, q, q_r, k_r, v, mem, B, T, D, C, nC, scale):
        """То же внимание, что в forward_parallel, но без float-маски и удвоенной головы:
        окно (RoPE) — flex_attention по всей последовательности с блочной маской; память (без RoPE) —
        плотный softmax по S слотам чанка; две части сливаются точно по logsumexp."""
        y1, lse1 = _flex_local(q_r, k_r, v, C, scale, self.cfg.window_chunks)                 # [B,H,T,dh], [B,H,T]
        if not (self.reads_memory and mem is not None):
            return self.out(y1.transpose(1, 2).reshape(B, T, D))
        km, vm, b = self._mem_kv(mem, B, nC, C, q.device)             # [B,H,nC,S,dh], [B,nC,S]
        qn = q.view(B, self.H, nC, C, self.dh)
        s2 = torch.einsum("bhncd,bhnsd->bhncs", qn, km).float() * scale + b[:, None, :, None, :].float()
        # пустые слоты (-inf): конечное -1e30, чтобы backward logsumexp по строке без памяти не дал NaN;
        # вес такой памяти при слиянии exp(-1e30 - lse) = 0
        s2 = s2.clamp_min(-1e30)
        lse2 = torch.logsumexp(s2, -1)                                  # [B,H,nC,C]
        p2 = torch.exp(s2 - lse2[..., None])
        y2 = torch.einsum("bhncs,bhnsd->bhncd", p2.to(vm.dtype), vm).reshape(B, self.H, T, self.dh)
        lse1 = lse1.float()
        lse2 = lse2.reshape(B, self.H, T)
        lse = torch.logaddexp(lse1, lse2)
        w1 = torch.exp(lse1 - lse)[..., None]
        w2 = torch.exp(lse2 - lse)[..., None]
        y = (y1.float() * w1 + y2.float() * w2).to(y1.dtype)
        return self.out(y.transpose(1, 2).reshape(B, T, D))

    # ------------------------------------------------------------- inference
    def forward_step(self, x, cos, sin, cache, in_chunk_pos, mem=None):
        """
        Инкрементальный шаг: x [B,n,D] — n новых токенов внутри одного чанка.
        cache: dict(k_prev, v_prev, k_cur, v_cur) для local, или (k, v) для full.
        in_chunk_pos: позиция первого нового токена внутри чанка.
        mem: (km, vm, bias) уже спроецированная память для текущего чанка или None.
        """
        cfg = self.cfg
        B, n, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self.split(q), self.split(k), self.split(v)
        q_r, k_r = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scale = 1.0 / math.sqrt(self.dh)
        if cfg.mem_mode in ("kv", "kvsel") and self.reads_memory:   # K без RoPE текущего чанка -> в память при закрытии
            cache["kraw_cur"] = k if cache.get("kraw_cur") is None else torch.cat([cache["kraw_cur"], k], 2)

        if cfg.mode == "full":
            # Честный бейзлайн: предвыделенный KV-кэш (рост удвоением), запись на место,
            # при генерации по одному токену — SDPA без маски.
            T0 = cache.get("len", 0)
            if cache.get("k") is None or T0 + n > cache["k"].shape[2]:
                cap = max(1024, 2 * (T0 + n))
                kb = k_r.new_empty(B, self.H, cap, self.dh)
                vb = v.new_empty(B, self.H, cap, self.dh)
                if T0:
                    kb[:, :, :T0] = cache["k"][:, :, :T0]
                    vb[:, :, :T0] = cache["v"][:, :, :T0]
                cache["k"], cache["v"] = kb, vb
            cache["k"][:, :, T0:T0 + n] = k_r
            cache["v"][:, :, T0:T0 + n] = v
            Tk = cache["len"] = T0 + n
            K_, V_ = cache["k"][:, :, :Tk], cache["v"][:, :, :Tk]
            if n == 1:
                y = F.scaled_dot_product_attention(q_r, K_, V_)
            else:
                mask = torch.ones(n, Tk, dtype=torch.bool, device=x.device).tril(Tk - n)
                y = F.scaled_dot_product_attention(q_r, K_, V_, attn_mask=mask)
            return self.out(y.transpose(1, 2).reshape(B, n, D))

        cache["k_cur"] = k_r if cache.get("k_cur") is None else torch.cat([cache["k_cur"], k_r], 2)
        cache["v_cur"] = v if cache.get("v_cur") is None else torch.cat([cache["v_cur"], v], 2)
        ks, vs = [cache["k_cur"]], [cache["v_cur"]]
        n_prev = 0
        if cache.get("k_prev") is not None:
            ks.insert(0, cache["k_prev"]); vs.insert(0, cache["v_prev"])
            n_prev = cache["k_prev"].shape[2]
        kl, vl = torch.cat(ks, 2), torch.cat(vs, 2)
        Tc = cache["k_cur"].shape[2]
        # запрос i (абс. внутри чанка in_chunk_pos+i) видит весь prev и cur[:in_chunk_pos+i+1]
        qi = torch.arange(n, device=x.device)[:, None] + in_chunk_pos
        kj = torch.arange(Tc, device=x.device)[None, :]
        m_cur = kj <= qi
        m = torch.cat([torch.ones(n, n_prev, dtype=torch.bool, device=x.device), m_cur], 1)
        s_loc = torch.einsum("bhcd,bhsd->bhcs", q_r, kl) * scale
        s_loc = s_loc.masked_fill(~m, NEG_INF)

        if self.reads_memory and mem is not None:
            km, vm, bias = mem[:3]  # [B,H,S,dh], [B,H,S,dh], [B,S]
            s_mem = torch.einsum("bhcd,bhsd->bhcs", q, km) * scale + bias[:, None, None, :].to(q.dtype)
            extra = self._kvsel_step(q, mem[3]) if len(mem) > 3 and mem[3] is not None else None
            if extra is not None:    # kvsel: чанки, добранные каждым токеном по q·mean(K), без смещения роутера
                ke, ve, me = extra
                s2 = (torch.einsum("bhcd,bhsd->bhcs", q, ke) * scale).masked_fill(~me, NEG_INF)
                s_mem, vm = torch.cat([s_mem, s2], -1), torch.cat([vm, ve], 2)
            s = torch.cat([s_loc, s_mem], -1)
            p = F.softmax(s.float(), -1).to(q.dtype)
            L = kl.shape[2]
            y = p[..., :L] @ vl + p[..., L:] @ vm
        else:
            p = F.softmax(s_loc.float(), -1).to(q.dtype)
            y = p @ vl
        return self.out(y.transpose(1, 2).reshape(B, n, D))


_mask_cache = {}


def local_mask(nC, C, device, dtype):
    key = (nC, C, str(device), dtype)
    if key not in _mask_cache:
        i = torch.arange(C, device=device)[:, None]
        j = torch.arange(2 * C, device=device)[None, :]
        allowed = (j < C) | ((j - C) <= i)  # prev chunk целиком + causal внутри текущего
        m = torch.zeros(nC, C, 2 * C, device=device, dtype=dtype)
        m.masked_fill_(~allowed[None], NEG_INF)
        m[0, :, :C] = NEG_INF  # у первого чанка нет предыдущего
        _mask_cache[key] = m
    return _mask_cache[key]


class Block(nn.Module):
    def __init__(self, cfg, reads_memory):
        super().__init__()
        self.ln1 = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, reads_memory)
        self.ln2 = nn.RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward_parallel(self, x, cos, sin, mem=None):
        x = x + self.drop(self.attn.forward_parallel(self.ln1(x), cos, sin, mem))
        return x + self.drop(self.mlp(self.ln2(x)))

    def forward_step(self, x, cos, sin, cache, icp, mem=None):
        x = x + self.attn.forward_step(self.ln1(x), cos, sin, cache, icp, mem)
        return x + self.mlp(self.ln2(x))


# ----------------------------------------------------------------------------
# Писатель энграмм и роутер
# ----------------------------------------------------------------------------
class EngramWriter(nn.Module):
    """Сжимает C скрытых состояний чанка в M латентов (cross-attention с M обучаемыми запросами)."""

    def __init__(self, cfg: EngramConfig):
        super().__init__()
        D = cfg.d_model
        self.cfg = cfg
        self.H = cfg.n_head
        self.ln = nn.RMSNorm(D)
        self.pos = nn.Parameter(torch.randn(cfg.chunk, D) * 0.02)
        self.queries = nn.Parameter(torch.randn(cfg.slots, D) * 0.02)
        self.kv = nn.Linear(D, 2 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.ln2 = nn.RMSNorm(D)
        self.mlp = MLP(cfg)
        self.to_lat = nn.Linear(D, cfg.d_latent, bias=False)
        self.lat_norm = nn.RMSNorm(cfg.d_latent)
        # сигнатура чанка для индекса
        self.to_sig = nn.Linear(cfg.d_latent, cfg.d_sig, bias=False)

    def forward(self, h):
        """h [B,nC,C,D] -> latents [B,nC,M,dl], sig [B,nC,d_sig] (нормированная)"""
        B, nC, C, D = h.shape
        H, dh = self.H, D // self.H
        x = self.ln(h) + self.pos[:C]
        k, v = self.kv(x).chunk(2, -1)
        k = k.view(B, nC, C, H, dh).transpose(2, 3)  # [B,nC,H,C,dh]
        v = v.view(B, nC, C, H, dh).transpose(2, 3)
        q = self.queries.view(1, 1, -1, H, dh).transpose(2, 3).expand(B, nC, H, -1, dh)
        y = F.scaled_dot_product_attention(q, k, v)  # [B,nC,H,M,dh]
        y = y.transpose(2, 3).reshape(B, nC, -1, D)
        z = self.queries + self.o(y)
        z = z + self.mlp(self.ln2(z))
        lat = self.lat_norm(self.to_lat(z))
        sig = F.normalize(self.to_sig(lat.mean(2)), dim=-1)
        return lat, sig


class ReaderBlock(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.H = n_head
        self.ln1, self.ln2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.proj = nn.Linear(2 * d, d, bias=False)

    def forward(self, x):  # [N,L,d], двунаправленное внимание
        N, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(N, L, 3, self.H, d // self.H).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(N, L, d))
        a, b = self.fc(self.ln2(x)).chunk(2, -1)
        return x + self.proj(F.silu(a) * b)


class Reader(nn.Module):
    """
    Перечитывание: по сырым id токенов чанка (их хранение — 2 байта/токен) и его энграмме
    строит по латенту на каждый токен. Функция только от (токены чанка, энграмма чанка),
    поэтому на обучении считается сразу для всех чанков, а на инференсе — только для
    выбранных роутером, из id, подгруженных с диска.
    """

    def __init__(self, cfg: EngramConfig):
        super().__init__()
        d = cfg.d_latent
        self.inp = nn.Linear(cfg.d_model, d, bias=False)
        self.pos = nn.Parameter(torch.randn(cfg.chunk, d) * 0.02)
        self.lat_in = nn.Linear(cfg.d_latent, d, bias=False)
        self.blocks = nn.ModuleList([ReaderBlock(d, max(1, d // 64)) for _ in range(cfg.reader_layers)])
        self.norm = nn.RMSNorm(d)

    def forward(self, tok_emb, lat):
        """tok_emb [N,C,D], lat [N,M,dl] -> [N,C,dl]"""
        M = lat.shape[1]
        x = torch.cat([self.lat_in(lat), self.inp(tok_emb) + self.pos[: tok_emb.shape[1]]], 1)
        for b in self.blocks:
            x = b(x)
        return self.norm(x[:, M:])


class Router(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.q = nn.Linear(cfg.d_model, cfg.d_sig, bias=False)
        self.ln = nn.RMSNorm(cfg.d_model)
        self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))

    def query(self, h_last):  # [..., D] -> [..., d_sig]
        return F.normalize(self.q(self.ln(h_last)), dim=-1)

    def logits(self, q, sig):  # q [B,J,ds], sig [B,I,ds] -> [B,J,I]
        return torch.einsum("bjd,bid->bji", q, sig) * self.log_tau.exp()


# ----------------------------------------------------------------------------
# Модель
# ----------------------------------------------------------------------------
class BitLinear(nn.Linear):
    """BitNet b1.58: веса квантуются в {-1,0,1}·mean|W| (на тензор), активации — в int8 absmax по токену.
    Прямой проход — квантованный, градиент идёт в fp-веса мимо округления (STE). Параметров не добавляет."""

    def forward(self, x):
        w = self.weight
        s = w.abs().mean().clamp_min(1e-5)
        w = w + ((w / s).round().clamp(-1, 1) * s - w).detach()
        xs = 127.0 / x.abs().amax(-1, keepdim=True).clamp_min(1e-5)
        x = x + ((x * xs).round().clamp(-128, 127) / xs - x).detach()
        return F.linear(x, w, self.bias)


class EngramLM(nn.Module):
    def __init__(self, cfg: EngramConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        use_mem = cfg.mode == "engram"
        self.blocks = nn.ModuleList(
            [Block(cfg, reads_memory=use_mem and i >= cfg.write_layer) for i in range(cfg.n_layer)]
        )
        self.ln_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight
        if use_mem and cfg.mem_mode != "sel":
            self.writer = EngramWriter(cfg)
            self.router = Router(cfg)
            if cfg.reread_k > 0:
                self.reader = Reader(cfg)
        self.apply(self._init)
        if cfg.ternary:     # линейные слои блоков (внимание, MLP, гейт) — тернарные; эмбеддинг/голова/роутер — полные
            for m in self.blocks.modules():
                if type(m) is nn.Linear:
                    m.__class__ = BitLinear

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, -2.0)      # единственный Linear с bias — гейт сжатой ветки: старт ~0,12
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    # ---------------------------------------------------------------- routing
    def route_parallel(self, h_w, lat, sig, k):
        """
        Для каждого чанка j выбрать top-k чанков из кандидатов i <= j-2,
        запрос — из последнего токена чанка j-lag.
        Возвращает idx [B,nC,k], bias [B,nC,k] (= log p роутера, -inf для пустых).
        """
        cfg = self.cfg
        B, nC = sig.shape[:2]
        C, lag = cfg.chunk, cfg.route_lag
        last = h_w.view(B, nC, C, -1)[:, :, -1]  # [B,nC,D] — последний токен каждого чанка
        q_src = torch.cat([last.new_zeros(B, lag, last.shape[-1]), last[:, :-lag]], 1) if nC > lag else last.new_zeros(B, nC, last.shape[-1])
        q = self.router.query(q_src)
        logit = self.router.logits(q, sig).float()  # [B,nC,nC]
        j = torch.arange(nC, device=sig.device)[:, None]
        i = torch.arange(nC, device=sig.device)[None, :]
        valid = i <= j - cfg.window_chunks          # кандидаты — чанки вне точного окна
        logit = logit.masked_fill(~valid, NEG_INF)
        has = valid.any(-1)  # [nC]
        logp = torch.log_softmax(torch.where(has[:, None], logit, torch.zeros_like(logit)), -1)
        logp = logp.masked_fill(~valid, NEG_INF)
        self._route_logp, self._route_valid = logp, valid
        kk = min(k, nC)
        val, idx = logp.topk(kk, dim=-1)
        return idx, val

    # ---------------------------------------------------------- parallel fwd
    @torch.no_grad()
    def _teacher_chunks(self, blk, x, nC):
        """Учитель для роутера: куда смотрело бы полное внимание первого слоя памяти (q,k без RoPE, как в
        памяти) среди токенов чанков вне окна. -> A [B,nC,nC]: доля массы внимания запросов чанка j на чанк i
        (среднее по токенам и головам), строки без кандидатов — нули."""
        cfg = self.cfg
        C, W = cfg.chunk, cfg.window_chunks
        B, T, _ = x.shape
        a = blk.attn
        q, k, _ = a.qkv(blk.ln1(x)).chunk(3, -1)
        q, k = a.split(q), a.split(k)                                  # [B,H,T,dh]
        tq = torch.arange(T, device=x.device) // C
        cand = tq[None, :] <= tq[:, None] - W                          # [T(q),T(k)]
        out = []
        for b in range(B):
            s = (q[b] @ k[b].transpose(-1, -2)).float() / math.sqrt(a.dh)   # [H,T,T]
            s = s.masked_fill(~cand, NEG_INF)
            p = torch.softmax(s, -1).nan_to_num(0.0)                    # строки без кандидатов -> 0
            p = p.view(a.H, nC, C, nC, C).sum(-1).mean((0, 2))          # [nC(q), nC(k)]
            out.append(p)
        return torch.stack(out)

    def forward(self, tokens, targets=None, return_aux=False):
        cfg = self.cfg
        B, T = tokens.shape
        C = cfg.chunk
        pad = (-T) % C if cfg.mode != "full" else 0
        if pad:
            tokens = F.pad(tokens, (0, pad))
        Tp = tokens.shape[1]
        pos = torch.arange(Tp, device=tokens.device)
        cos, sin = rope_cos_sin(pos, cfg.head_dim)
        x = self.emb(tokens)
        mem = None
        aux = {}
        for li, blk in enumerate(self.blocks):
            if cfg.mode == "engram" and li == cfg.write_layer and cfg.mem_mode != "sel":
                nC = Tp // C
                lat, sig = self.writer(x.view(B, nC, C, -1))
                k = cfg.train_top_k if self.training else cfg.top_k
                idx, bias = self.route_parallel(x, lat, sig, k)
                g = idx.clamp_min(0)
                if cfg.mem_mode == "kv" and getattr(self, "oracle_sel", None) is not None:
                    # диагностика: выбор задан снаружи (sel [B,nC,nC]), смещение 0
                    sel = self.oracle_sel
                    mem = ("kv", _mem_block_mask(sel, C, Tp), torch.zeros(sel.shape, device=x.device))
                    x = blk.forward_parallel(x, cos, sin, mem)
                    continue
                if cfg.mem_mode in ("kv", "kvsel"):        # таблица выбора [B,nC,nC] и смещения роутера
                    ok = torch.isfinite(bias)
                    gi = torch.where(ok, g, nC)                # пустые выборы -> лишний столбец, потом отрезаем
                    sel = torch.zeros(B, nC, nC + 1, dtype=torch.bool, device=x.device)
                    sel = sel.scatter(2, gi, ok)[..., :nC].contiguous()
                    biasT = torch.zeros(B, nC, nC + 1, dtype=torch.float32, device=x.device)
                    biasT = biasT.scatter(2, gi, torch.where(ok, bias.float(), 0.0))[..., :nC].contiguous()
                    mem = ("kv", sel if cfg.mem_mode == "kvsel" else _mem_block_mask(sel, C, Tp), biasT)
                    aux = dict(idx=idx, bias=bias)
                    if self.training and cfg.router_distill > 0 and targets is not None:
                        A = self._teacher_chunks(blk, x, nC)                 # [B,nC,nC]
                        lp = self._route_logp.clamp_min(-1e4)
                        rows = self._route_valid.any(-1)[None].expand(B, -1)   # [B,nC]
                        kl = (A * (torch.log(A.clamp_min(1e-9)) - lp)).masked_fill(A <= 0, 0.0).sum(-1)
                        aux["router_kl"] = kl[rows].mean() if rows.any() else kl.sum() * 0
                    x = blk.forward_parallel(x, cos, sin, mem)
                    continue
                mem = (lat, g, bias)                       # выбор — в слоях, после проекции K/V
                R = min(cfg.reread_k, g.shape[-1])
                if R > 0:
                    # перечитываем лучшие R чанков (topk отсортирован по убыванию)
                    te = self.emb(tokens).view(B * nC, C, -1)
                    tl = self.reader(te, lat.reshape(B * nC, cfg.slots, -1)).view(B, nC, C, -1)
                    gr = g[..., :R]
                    mem = (lat, g, bias, tl, gr, bias[..., :R])
                aux = dict(idx=idx, bias=bias)
            x = blk.forward_parallel(x, cos, sin, mem)
        logits = self.head(self.ln_f(x))[:, :T]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-100)
            if "router_kl" in aux:
                loss = loss + cfg.router_distill * aux["router_kl"]
        if return_aux:
            return logits, loss, aux
        return logits, loss
