import os
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Синтетика: multi-needle associative recall.
# Иголки "KEY k v" разбросаны в шуме, в конце запросы
# "ASK k ?" — модель должна вспомнить v.
# Иголки находятся дальше локального окна (2C), поэтому модель без
# памяти решить задачу не может (точность ~1/190), полный трансформер может.
# ---------------------------------------------------------------------------
PAD, KEY, VAL, ASK = 0, 1, 2, 3
VMIN, VMAX = 10, 200      # значения и шум
KMIN, KMAX = 200, 256     # ключи


def recall_batch(B, T, n_needles=8, n_queries=None, device="cpu", gen=None, min_gap=128, span=None):
    """span: иголки кладутся только в последние span токенов перед min_gap (curriculum);
    None — по всей длине. min_gap: минимальное расстояние от последней иголки до запросов."""
    g = gen or np.random.default_rng()
    n_queries = n_queries or n_needles
    if n_needles < 1 or n_needles > KMAX - KMIN:
        raise ValueError(f"n_needles must be in [1, {KMAX - KMIN}], got {n_needles}")
    if n_queries < 1 or n_queries > n_needles:
        raise ValueError(f"n_queries must be in [1, {n_needles}], got {n_queries}")
    x = g.integers(VMIN, VMAX, size=(B, T + 1))
    tgt = np.full((B, T + 1), -100, dtype=np.int64)
    q_len = 3 * n_queries
    hay_end = T + 1 - q_len - min_gap
    lo = 0 if span is None else max(0, hay_end - span)
    if hay_end <= lo or (hay_end - lo) // 3 < n_needles:
        raise ValueError(
            f"Insufficient haystack capacity for {n_needles} needles: "
            f"hay_end={hay_end}, lo={lo}, T={T}, min_gap={min_gap}, q_len={q_len}"
        )
    for b in range(B):
        keys = g.choice(np.arange(KMIN, KMAX), n_needles, replace=False)
        vals = g.integers(VMIN, VMAX, size=n_needles)
        pos = lo + np.sort(g.choice((hay_end - lo) // 3, n_needles, replace=False)) * 3
        for k, v, p in zip(keys, vals, pos):
            x[b, p:p + 3] = [KEY, k, v]
        p = T + 1 - q_len
        for i in g.choice(n_needles, n_queries, replace=False):
            x[b, p:p + 3] = [ASK, keys[i], vals[i]]
            tgt[b, p + 2] = vals[i]
            p += 3
    xt = torch.from_numpy(x).to(device)
    return xt[:, :-1], torch.from_numpy(tgt[:, 1:]).to(device)


# ---------------------------------------------------------------------------
# Текст: плоский файл токенов (uint16/uint32), см. prepare_data.py
# ---------------------------------------------------------------------------
class TokenFile:
    def __init__(self, path, dtype=np.uint16):
        self.dtype = np.dtype(dtype)
        self.data = np.memmap(path, dtype=self.dtype, mode="r")

    def batch(self, B, T, device, gen=None):
        if len(self.data) <= T:
            raise ValueError(f"TokenFile length ({len(self.data)}) must exceed T ({T})")
        g = gen or np.random.default_rng()
        ix = g.integers(0, len(self.data) - T, size=B)
        x = np.stack([self.data[i:i + T + 1].astype(np.int64) for i in ix])
        x = torch.from_numpy(x).to(device)
        return x[:, :-1], x[:, 1:]

    def close(self):
        mm = getattr(self, "data", None)
        if mm is not None:
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
            self.data = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
