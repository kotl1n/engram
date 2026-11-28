import os
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Синтетика: multi-needle associative recall.
# Иголки "KEY k VAL v" разбросаны в шуме, в конце запросы
# "ASK k VAL ?" — модель должна вспомнить v.
# Иголки находятся дальше локального окна (2C), поэтому модель без
# памяти решить задачу не может (точность ~1/190), полный трансформер может.
# ---------------------------------------------------------------------------
PAD, KEY, VAL, ASK = 0, 1, 2, 3
VMIN, VMAX = 10, 200      # значения и шум
KMIN, KMAX = 200, 256     # ключи


def recall_batch(B, T, n_needles=8, n_queries=None, device="cpu", gen=None, min_gap=128):
    g = gen or np.random.default_rng()
    n_queries = n_queries or n_needles
    x = g.integers(VMIN, VMAX, size=(B, T + 1))
    tgt = np.full((B, T + 1), -100, dtype=np.int64)
    q_len = 4 * n_queries
    hay_end = T + 1 - q_len - min_gap
    for b in range(B):
        keys = g.choice(np.arange(KMIN, KMAX), n_needles, replace=False)
        vals = g.integers(VMIN, VMAX, size=n_needles)
        pos = np.sort(g.choice(hay_end // 4, n_needles, replace=False)) * 4
        for k, v, p in zip(keys, vals, pos):
            x[b, p:p + 4] = [KEY, k, VAL, v]
        p = T + 1 - q_len
        for i in g.choice(n_needles, n_queries, replace=False):
            x[b, p:p + 4] = [ASK, keys[i], VAL, vals[i]]
            tgt[b, p + 3] = vals[i]
            p += 4
    xt = torch.from_numpy(x).to(device)
    return xt[:, :-1], torch.from_numpy(tgt[:, 1:]).to(device)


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
