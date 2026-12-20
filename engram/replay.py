"""Engram V13 Replay for Hugging Face models: a token-ID archive plus exact re-reading of one selected window.

Ported from the Quark V13 work (`Bank.choose`). The whole history is kept as token IDs (2 or 4 bytes per token) with
their frequencies. For a question, windows are scored by the question's rare tokens and by ordered neighbour matches;
the best historical window (half the budget) and the end of the history with the question are re-read by the model
with compacted positions. Nothing is trained and the code to retrieve is never given to the selector.
"""

import numpy as np


class TokenBank:
    """Token-ID archive with frequencies. `x` is the history including the question at its end."""

    def __init__(self, x, vocab):
        x = np.asarray(x)
        if x.ndim != 1 or not len(x) or x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= vocab:
            raise ValueError("token ids must be a nonempty 1-D integer array below the vocabulary size")
        self.x = x.astype(np.uint16 if vocab <= 65536 else np.uint32, copy=True)
        self.x.flags.writeable = False
        self.freq = np.bincount(self.x, minlength=vocab).astype(np.uint32)

    def nbytes(self):
        return self.x.nbytes + self.freq.nbytes

    def choose(self, q, width=512):
        """Ranges [(lo, hi), ...] to re-read for question ids `q` (the end of the history)."""
        x, n = self.x, len(self.x)
        if not 256 <= width <= 32768:
            raise ValueError("width must be within [256, 32768]")
        if n <= width:
            return [(0, n)]
        if len(q) == 0:
            return [(n - width, n)]
        stop = n - width // 2
        w = width - width // 2
        a = np.asarray(q)[-128:].astype(x.dtype)
        anchors = [int(t) for t in np.unique(a) if 0 < self.freq[t] <= max(8, n // 100)]
        anchors.sort(key=lambda t: self.freq[t])
        if not anchors:
            return [(n - width, n)]
        # Score 64-token windows (two overlapping 32-token bins per hit) by rare shared ids and ordered neighbours.
        scores = np.zeros((stop + 31) // 32 + 1, dtype=np.float32)
        centers = np.zeros_like(scores, dtype=np.int64)
        strength = np.zeros_like(scores)
        for t in anchors[:16]:
            pos = np.flatnonzero(x[:stop] == t)
            weight = np.log((n + 1) / (1 + int(self.freq[t])))
            val = np.full(len(pos), weight, dtype=np.float32)
            for j in np.flatnonzero(a == t)[:3]:
                for d in (-1, 1):
                    if 0 <= j + d < len(a):
                        val += weight * (x[np.clip(pos + d, 0, stop - 1)] == a[j + d])
            for bins in (pos // 32, pos // 32 + 1):
                if not len(bins):
                    continue
                order = np.lexsort((-val, bins))
                p = order[np.r_[True, np.diff(bins[order]) != 0]]
                k = bins[p]
                scores[k] += val[p]
                better = val[p] > strength[k]
                centers[k[better]] = pos[p[better]]
                strength[k[better]] = val[p[better]]
        if not scores.max():
            return [(n - width, n)]
        at = int(centers[scores.argmax()])
        lo = min(max(0, at - w // 3), stop - w)
        return [(lo, lo + w), (stop, n)]

    def window(self, q, width=512):
        """The token ids to re-read, and the ranges they come from."""
        ranges = self.choose(q, width)
        return np.concatenate([self.x[a:b] for a, b in ranges]).astype(np.int64), ranges
