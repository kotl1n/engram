"""Engram V13 Replay for Hugging Face models: a token-ID archive plus exact re-reading of one selected window.

Ported from the Quark V13 work (`Bank.choose`). The whole history is kept as token IDs (2 or 4 bytes per token) with
their frequencies. For a question, windows are scored by the question's rare tokens and by ordered neighbour matches;
the best historical window (half the budget) and the end of the history with the question are re-read by the model
with compacted positions. Nothing is trained and the code to retrieve is never given to the selector.
"""

import re

import numpy as np

# Answers that say the re-read window does not hold the answer (then ask the full cache instead).
ABSTAIN = re.compile(r"\b(none|no character|no one|nobody|not mentioned|not specified|not stated|cannot be determined"
                     r"|unknown|no information|not provided|doesn't|does not|there is no)\b", re.I)


def prefer_replay(coverage, answer, threshold=0.4):
    """Router: keep the replay answer when the question's rare words were found together in the re-read window
    (`coverage` >= threshold) and the model did not say the answer is missing; otherwise answer from the full
    (Engram) cache. Calibrated on key retrieval and NoLiMa (RESULTS.md §18): it keeps replay's 36/40 and 33/40 on
    keys at 32k/128k and stays within 2 of the cache on NoLiMa at 32k, where replay alone scores 0."""
    return coverage >= threshold and not ABSTAIN.search(answer)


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

    def _anchors(self, a):
        """The question's rare ids (rarest first): seen at most max(8, 1% of the history) times."""
        n = len(self.x)
        anchors = [int(t) for t in np.unique(a) if 0 < self.freq[t] <= max(8, n // 100)]
        anchors.sort(key=lambda t: self.freq[t])
        return anchors

    def coverage(self, q, ranges):
        """Share of the question's rare-token weight (idf of its 16 rarest ids) that occurs in the selected
        historical window, in [0, 1]. The last range (the tail, which holds the question itself) is not counted
        unless it is the only one, i.e. the whole history is re-read. A question whose key words occur together in
        one window scores near 1; one whose answer is linked only by meaning (NoLiMa) or names something absent
        scores low. This is the router's signal: replay when high, the full (Engram) cache otherwise."""
        if len(ranges) == 1 and ranges[0] == (0, len(self.x)):
            return 1.0
        anchors = self._anchors(np.asarray(q)[-128:].astype(self.x.dtype))[:16]
        if not anchors:
            return 0.0
        n = len(self.x)
        w = {t: np.log((n + 1) / (1 + int(self.freq[t]))) for t in anchors}
        seen = set()
        for lo, hi in ranges[:-1]:
            seen.update(np.intersect1d(self.x[lo:hi], np.array(anchors, dtype=self.x.dtype)).tolist())
        return float(sum(w[t] for t in anchors if t in seen) / sum(w.values()))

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
        anchors = self._anchors(a)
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

    def route(self, q, width=2048, threshold=0.4, select=None, *, document_end=None):
        """Replay or full cache for question ids `q`: (use_replay, ids, ranges, coverage). `select` (default `q`)
        are the ids that drive window selection, e.g. the question with its prompt wrapper."""
        ranges = self.choose(q if select is None else select, width)
        c = self.coverage(q, ranges)
        if document_end is not None and ranges != [(0, len(self.x))]:
            # Evaluate recent document text separately. Never count the prompt.
            left, right = ranges[-1]
            end = min(document_end, right)
            if left < end:
                c = max(c, self.coverage(q, [(left,end), (end,len(self.x))]))
        ids = np.concatenate([self.x[a:b] for a, b in ranges]).astype(np.int64)
        return c >= threshold, ids, ranges, c

    def attention_ranges(self, votes, budget, chunk=32, offset=0, span=256, stop=None, avoid=()):
        """Disjoint history ranges, `span` tokens each and `budget` in total, around the chunks with the most
        `votes` (from `engram.hf_offload.attention_votes`; chunk c holds cached positions [c*chunk, (c+1)*chunk),
        i.e. bank positions shifted by `offset`), below `stop` and outside the `avoid` ranges."""
        stop = len(self.x) if stop is None else stop
        taken = list(avoid)
        out = []
        for c in np.argsort(-np.asarray(votes), kind="stable"):
            if budget < span or votes[c] <= 0:
                break
            mid = int(c) * chunk + chunk // 2 - offset
            lo = min(max(0, mid - span // 2), stop - span)
            if lo < 0 or any(lo < b and a < lo + span for a, b in taken):
                continue
            out.append((lo, lo + span))
            taken.append((lo, lo + span))
            budget -= span
        return sorted(out)

    def mixed(self, q, width=2048, votes=None, chunk=32, offset=0, lexical=0.5, span=256):
        """Ranges to re-read: the tail (half of `width`), the best lexical window (`lexical` of the rest) and
        windows around the chunks the model's attention voted for (the remainder). Without votes, `choose`."""
        n = len(self.x)
        if votes is None or n <= width:
            return self.choose(q, width)
        stop = n - width // 2
        budget = width - width // 2
        ranges = []
        lex = int(budget * lexical) // 2 * 2
        if lex >= 128:
            r = self.choose(q, max(256, 2 * lex))
            if len(r) == 2 and r[0][1] - r[0][0] >= lex:
                lo = min(r[0][0], stop - lex)
                ranges.append((lo, lo + lex))
        budget -= sum(b - a for a, b in ranges)
        ranges += self.attention_ranges(votes, budget, chunk, offset, span, stop, ranges)
        return sorted(ranges) + [(stop, n)]

    def window(self, q, width=512):
        """The token ids to re-read, and the ranges they come from."""
        ranges = self.choose(q, width)
        return np.concatenate([self.x[a:b] for a, b in ranges]).astype(np.int64), ranges
