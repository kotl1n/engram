"""
Инкрементальный инференс: префилл и генерация через один и тот же путь.

Состояние модели на инференсе:
  - KV-кэш только для 2C последних токенов в каждом слое (константа)
  - буфер скрытых состояний текущего чанка на write_layer (C x D)
  - EngramStore: сигнатуры (VRAM) + энграммы (VRAM/RAM/SSD)
  - спроецированная память на текущий чанк: k*M слотов на каждый верхний слой

Жизненный цикл чанка c:
  конец чанка c  -> writer(h чанка c) -> store.append
                 -> роутер выбирает top-k для чанка c+lag -> fetch_async
  начало чанка j -> ждём future (обычно уже готов), проецируем латенты в K/V
"""
import torch
from .model import EngramLM, rope_cos_sin


class EngramState:
    def __init__(self, model: EngramLM, B, device, backend="device", path=None, capacity_chunks=1 << 14):
        cfg = model.cfg
        if cfg.mode == "engram" and cfg.mem_mode in ("sel", "kvsel"):
            raise NotImplementedError(f"Incremental inference is not implemented for mem_mode={cfg.mem_mode!r}")
        self.model, self.cfg, self.B, self.device = model, cfg, B, device
        self.pos = 0
        self.caches = [dict() for _ in model.blocks]
        self.wbuf = []
        self.tbuf = []      # id токенов текущего чанка (для перечитывания)
        self.pending = {}   # chunk_id -> (future, bias)
        self.cur_mem = None  # список (km, vm, bias) по слоям
        self.store = None
        if cfg.mode == "engram":
            dt = next(model.parameters()).dtype
            store_dt = dt if dt in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
            chunk_ids = cfg.chunk if (cfg.reread_k > 0 and cfg.mem_mode == "latent") else 0
            self.store = EngramStore(
                B, cfg.slots, cfg.d_latent, cfg.d_sig, device, backend, path,
                capacity_chunks, dtype=store_dt, chunk=chunk_ids, vocab_size=cfg.vocab_size,
            )
        self.t_wait = 0.0
        self.kvmem = [[] for _ in model.blocks]   # mem_mode=kv: K (без RoPE) и V закрытых чанков по слоям

    # ---------------------------------------------------------------- memory
    def vram_state_bytes(self):
        b = 0
        for c in self.caches:
            for t in c.values():
                if torch.is_tensor(t):
                    b += t.numel() * t.element_size()
        for layer_mem in self.kvmem:
            for km, vm in layer_mem:
                b += km.numel() * km.element_size() + vm.numel() * vm.element_size()
        if self.cur_mem is not None:
            for m in self.cur_mem:
                if m is not None:
                    b += m[0].numel() * m[0].element_size() + m[1].numel() * m[1].element_size()
        if self.store is not None:
            b += self.store.resident_bytes()
        b += sum(t.numel() * t.element_size() for t in self.wbuf)
        return b

    def close(self):
        if self.store is not None:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


from .store import EngramStore  # noqa: E402


@torch.no_grad()
def _begin_chunk(st: EngramState, j):
    cfg, model = st.cfg, st.model
    st.cur_mem = None
    if cfg.mode != "engram" or j not in st.pending:
        return
    if cfg.mem_mode == "kv":     # точные K/V выбранных чанков из хранилища по слоям
        idx, bias = st.pending.pop(j)
        C = cfg.chunk
        bb = bias.repeat_interleave(C, dim=-1)
        sel = idx.tolist()
        mem = []
        for li, blk in enumerate(model.blocks):
            if blk.attn.reads_memory:
                km = torch.cat([torch.cat([st.kvmem[li][i][0][b:b + 1] for i in sel[b]], 2) for b in range(st.B)], 0)
                vm = torch.cat([torch.cat([st.kvmem[li][i][1][b:b + 1] for i in sel[b]], 2) for b in range(st.B)], 0)
                mem.append((km, vm, bb))
            else:
                mem.append(None)
        st.cur_mem = mem
        return
    fut, bias = st.pending.pop(j)
    import time
    t0 = time.perf_counter()
    lat, ids = fut.result()  # [B,k,M,dl], [B,r,C]
    st.t_wait += time.perf_counter() - t0
    dt = next(model.parameters()).dtype
    lat = lat.to(dt)
    B, k, M, dl = lat.shape
    b = bias.repeat_interleave(M, dim=-1)
    tl = None
    if ids is not None:
        # перечитывание: Reader по сырым токенам выбранных чанков
        r, C = ids.shape[1], ids.shape[2]
        te = model.emb(ids.reshape(B * r, C))
        tl = model.reader(te, lat[:, :r].reshape(B * r, M, dl)).reshape(B, r * C, dl)
        bt = bias[:, :r].repeat_interleave(C, dim=-1)
    lat = lat.reshape(B, k * M, dl)
    mem = []
    for blk in model.blocks:
        if blk.attn.reads_memory:
            km, vm = blk.attn.mem_project(lat)  # [B,H,S,dh]
            bb = b
            if tl is not None:
                kt, vt = blk.attn.mem_project(tl, tokens=True)
                km, vm = torch.cat([km, kt], -2), torch.cat([vm, vt], -2)
                bb = torch.cat([b, bt], -1)
            mem.append((km, vm, bb))
        else:
            mem.append(None)
    st.cur_mem = mem


@torch.no_grad()
def _end_chunk(st: EngramState, c):
    cfg, model = st.cfg, st.model
    for li, cache in enumerate(st.caches):
        if cfg.mode == "full":
            continue
        kc, vc = cache.pop("k_cur"), cache.pop("v_cur")
        if "kraw_cur" in cache:
            st.kvmem[li].append((cache.pop("kraw_cur"), vc))
        keep = (cfg.window_chunks - 1) * cfg.chunk          # предыдущие чанки окна
        if cache.get("k_prev") is not None and keep > cfg.chunk:
            kc = torch.cat([cache["k_prev"], kc], 2)[:, :, -keep:]
            vc = torch.cat([cache["v_prev"], vc], 2)[:, :, -keep:]
        cache["k_prev"], cache["v_prev"] = kc, vc
    if cfg.mode != "engram":
        st.wbuf, st.tbuf = [], []
        return
    h = torch.cat(st.wbuf, 1)  # [B,C,D]
    ids = torch.cat(st.tbuf, 1) if (cfg.reread_k > 0 and cfg.mem_mode == "latent") else None
    st.wbuf, st.tbuf = [], []
    lat, sig = model.writer(h[:, None])
    st.store.append(lat[:, 0], sig[:, 0], ids)
    # роутинг для чанка j = c + lag: кандидаты i <= j-2
    j = c + cfg.route_lag
    n_cand = j - cfg.window_chunks + 1  # чанки вне окна: 0..j-window_chunks
    if n_cand <= 0:
        return
    q = model.router.query(h[:, -1])[:, None]  # [B,1,ds]
    sig_all = st.store.signatures()[:, :n_cand]
    logit = model.router.logits(q.float(), sig_all.float()).float()[:, 0]  # [B,n_cand]
    logp = torch.log_softmax(logit, -1)
    k = min(cfg.top_k, n_cand)
    val, idx = logp.topk(k, -1)
    if cfg.mem_mode == "kv":
        st.pending[j] = (idx, val)
        return
    st.pending[j] = (st.store.fetch_async(idx, min(cfg.reread_k, k)), val)


@torch.no_grad()
def step(st: EngramState, tokens):
    """tokens [B,n] -> logits [B,n,V]. Любая длина: префилл или по одному токену."""
    cfg, model = st.cfg, st.model
    n = tokens.shape[1]
    if n == 0:
        dt = next(model.parameters()).dtype
        return torch.empty((tokens.shape[0], 0, cfg.vocab_size), device=tokens.device, dtype=dt)
    C = cfg.chunk
    outs = []
    i = 0
    while i < n:
        icp = st.pos % C
        if icp == 0 and cfg.mode != "full":
            _begin_chunk(st, st.pos // C)
        take = n - i if cfg.mode == "full" else min(n - i, C - icp)
        seg = tokens[:, i:i + take]
        pos = torch.arange(st.pos, st.pos + take, device=tokens.device)
        cos, sin = rope_cos_sin(pos, cfg.head_dim)
        x = model.emb(seg)
        for li, blk in enumerate(model.blocks):
            if cfg.mode != "full" and li == cfg.write_layer:
                st.wbuf.append(x)
                if cfg.reread_k > 0 and cfg.mem_mode == "latent":
                    st.tbuf.append(seg)
            mem = st.cur_mem[li] if st.cur_mem is not None else None
            x = blk.forward_step(x, cos, sin, st.caches[li], icp, mem)
        outs.append(model.head(model.ln_f(x)))
        st.pos += take
        i += take
        if cfg.mode != "full" and st.pos % C == 0:
            _end_chunk(st, st.pos // C - 1)
    return torch.cat(outs, 1)


@torch.no_grad()
def generate(model, prompt, max_new, backend="device", path=None, temperature=0.0, state=None):
    if prompt.shape[1] == 0:
        raise ValueError("prompt must have at least 1 token")
    dev = prompt.device
    st = state or EngramState(model, prompt.shape[0], dev, backend, path)
    logits = step(st, prompt)[:, -1]
    if max_new <= 0:
        return torch.empty((prompt.shape[0], 0), dtype=prompt.dtype, device=dev), st
    out = []
    for _ in range(max_new):
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
        out.append(nxt)
        logits = step(st, nxt)[:, -1]
    return torch.cat(out, 1), st
