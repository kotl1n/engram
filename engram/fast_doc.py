"""Single-session document store. Same scorer as the upstream TokenBank."""

import numpy as np

if __package__:
    from .replay import TokenBank
else:
    from replay import TokenBank


class ReplayDocument:
    def __init__(self, vocab):
        self.freq = np.zeros(vocab, dtype=np.uint32)
        self.data = np.empty(0, dtype=np.uint16 if vocab <= 65536 else np.uint32)
        self.length = 0

    def __len__(self):
        return self.length

    def _reserve(self, size):
        if size > len(self.data):
            new = np.empty(max(size + 256, len(self.data) * 5 // 4), self.data.dtype)
            new[: self.length] = self.data[: self.length]
            self.data = new

    def nbytes(self):
        return self.data.nbytes + self.freq.nbytes

    def _checked(self, ids):
        ids = np.asarray(ids)
        if ids.ndim != 1 or (
            ids.size
            and (
                ids.dtype.kind not in "iu"
                or ids.min() < 0
                or ids.max() >= len(self.freq)
            )
        ):
            raise ValueError("expected one-dimensional in-vocabulary token ids")
        return ids.astype(self.data.dtype, copy=False)

    def extend(self, ids):
        ids = self._checked(ids)
        end = self.length + len(ids)
        self._reserve(end)
        self.data[self.length : end] = ids
        if len(ids) < 4096:
            np.add.at(self.freq, ids, 1)
        else:
            self.freq += np.bincount(ids, minlength=len(self.freq)).astype(np.uint32)
        self.length = end

    def since(self, start):
        return self.data[start : self.length].tolist()

    def route(
        self, suffix, q, width, threshold=0.4, select=None, *, include_tail=False
    ):
        # Session is serial. Use a temporary view and restore the exact histogram even on error.
        suffix = self._checked(suffix)
        end = self.length + len(suffix)
        if not end:
            raise ValueError("empty history")
        self._reserve(end)
        self.data[self.length : end] = suffix
        bank = TokenBank.__new__(TokenBank)
        bank.x = self.data[:end].view()
        bank.x.flags.writeable = False
        bank.freq = self.freq
        np.add.at(self.freq, suffix, 1)
        try:
            return bank.route(
                q,
                width,
                threshold,
                select,
                document_end=len(self) if include_tail else None,
            )
        finally:
            np.subtract.at(self.freq, suffix, 1)
