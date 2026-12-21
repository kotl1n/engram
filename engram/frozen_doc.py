"""Frozen document index with order-preserving tie-breaking for TokenBank."""

import numpy as np
from .replay import TokenBank


class Joined:
    """Read-only sequence for TokenBank.choose and coverage. Cross-boundary slices alone are joined."""

    def __init__(self, doc, suf):
        self.doc, self.suf = doc, suf
        self.dtype = np.result_type(doc.dtype, suf.dtype)

    def __len__(self):
        return len(self.doc) + len(self.suf)

    def __getitem__(self, key):
        n = len(self.doc)
        if isinstance(key, slice):
            start, stop, stride = key.indices(len(self))
            if stride != 1:
                raise ValueError("only contiguous ranges are supported")
            if stop <= n:
                return self.doc[start:stop]
            if start >= n:
                return self.suf[start - n : stop - n]
            return np.concatenate((self.doc[start:], self.suf[: stop - n]))
        idx = np.asarray(key)
        if idx.size == 0 or idx.max() < n:
            return self.doc[idx]
        if idx.min() >= n:
            return self.suf[idx - n]
        keep = idx < n
        out = np.empty(idx.shape, dtype=self.dtype)
        out[keep] = self.doc[idx[keep]]
        out[~keep] = self.suf[idx[~keep] - n]
        return out


class LocalBank(TokenBank):
    def _anchors(self, a):
        return sorted(
            super()._anchors(a), key=lambda t: (self.freq[t], self.original[t])
        )


class Frozen:
    def __init__(self, doc, vocab):
        array = np.asarray(doc)
        if (
            array.ndim != 1
            or array.dtype.kind not in "ui"
            or not len(array)
            or array.min() < 0
            or array.max() >= vocab
        ):
            raise ValueError
        self.vocab = vocab
        self.unique, codes, counts = np.unique(
            array.astype(np.uint32), return_inverse=True, return_counts=True
        )
        self.codes = codes.ravel().astype(
            np.uint16 if len(counts) <= 65536 else np.uint32
        )
        self.counts = counts.astype(np.uint32)

    def nbytes(self):
        return self.codes.nbytes + self.unique.nbytes + self.counts.nbytes

    def route(
        self, suffix, q, width, threshold=0.4, select=None, *, include_tail=False
    ):
        if select is None:
            select = q
        all_ids = np.concatenate(
            [np.asarray(a, dtype=np.int64) for a in (suffix, q, select)]
        )
        if len(all_ids) and (all_ids.min() < 0 or all_ids.max() >= self.vocab):
            raise ValueError
        idx = np.searchsorted(self.unique, all_ids)
        diff = (idx == len(self.unique)) | (
            self.unique[idx.clip(max=len(self.unique) - 1)] != all_ids
        )
        added, inv = np.unique(all_ids[diff], return_inverse=True)
        idx[diff] = len(self.unique) + inv.ravel()
        b = LocalBank.__new__(LocalBank)
        b.original = np.concatenate((self.unique, added.astype(np.uint32)))
        dtype = np.uint16 if len(b.original) <= 65536 else np.uint32
        loc = idx.astype(dtype)
        suf, qids, sids = np.split(loc, [len(suffix), len(suffix) + len(q)])
        b.freq = np.zeros(len(b.original), np.uint32)
        b.freq[: len(self.unique)] = self.counts
        np.add.at(b.freq, suf, 1)
        # Join only the slices the scorer requests.
        b.x = Joined(self.codes, suf)
        use, ids, ranges, c = b.route(
            qids,
            width,
            threshold,
            sids,
            document_end=len(self) if include_tail else None,
        )
        return use, b.original[ids].astype(np.int64), ranges, c

    def __len__(self):
        return len(self.codes)

    def since(self, start):
        return self.unique[self.codes[start:]].tolist()

    def thaw(self):
        from .fast_doc import ReplayDocument

        doc = ReplayDocument(self.vocab)
        doc.extend(self.unique[self.codes])
        return doc
