import os
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Синтетика: multi-needle associative recall.
# Иголки "KEY k1 k2 VAL v1 v2" разбросаны в шуме, в конце запросы
# "ASK k1 k2 VAL ? ?" — модель должна вспомнить v1 v2.
# Иголки находятся дальше локального окна (2C), поэтому модель без
# памяти решить задачу не может (точность ~1/190), полный трансформер может.
# ---------------------------------------------------------------------------
PAD, KEY, VAL, ASK = 0, 1, 2, 3
VMIN, VMAX = 10, 200      # значения и шум
KMIN, KMAX = 200, 256     # ключи


def recall_batch(B, T, n_needles=8, n_queries=4, device="cpu", gen=None, min_gap=128):
    g = gen or np.random.default_rng()
    x = g.integers(VMIN, VMAX, size=(B, T + 1))
    tgt = np.full((B, T + 1), -100, dtype=np.int64)
    q_len = 6 * n_queries
    hay_end = T + 1 - q_len - min_gap
    for b in range(B):
        keys = set()
        while len(keys) < n_needles:
            keys.add((int(g.integers(KMIN, KMAX)), int(g.integers(KMIN, KMAX))))
        keys = list(keys)
        vals = g.integers(VMIN, VMAX, size=(n_needles, 2))
        pos = np.sort(g.choice(hay_end // 6, n_needles, replace=False)) * 6
        for (k1, k2), (v1, v2), p in zip(keys, vals, pos):
            x[b, p:p + 6] = [KEY, k1, k2, VAL, v1, v2]
        qi = g.choice(n_needles, n_queries, replace=False)
        p = T + 1 - q_len
        for i in qi:
            (k1, k2), (v1, v2) = keys[i], vals[i]
            x[b, p:p + 6] = [ASK, k1, k2, VAL, v1, v2]
            tgt[b, p + 4] = v1
            tgt[b, p + 5] = v2
            p += 6
    xt = torch.from_numpy(x).to(device)
    inp = xt[:, :-1]
    tg = torch.from_numpy(tgt[:, 1:]).to(device)
    return inp, tg


# ---------------------------------------------------------------------------
# Текст: плоский файл токенов (uint16), см. prepare_data.py
# ---------------------------------------------------------------------------
class TokenFile:
    def __init__(self, path):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")

    def batch(self, B, T, device, gen=None):
        g = gen or np.random.default_rng()
        ix = g.integers(0, len(self.data) - T - 1, size=B)
        x = np.stack([self.data[i:i + T + 1].astype(np.int64) for i in ix])
        x = torch.from_numpy(x).to(device)
        return x[:, :-1], x[:, 1:]
