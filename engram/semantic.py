"""Inference-only sentence retrieval. Inputs to both models are ordinary text."""

import re
from pathlib import Path
import numpy as np


class Models:
    def __init__(self, directory, threads=3):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.models = {}
        for name in ("mini", "rank"):
            t = Tokenizer.from_file(str(Path(directory) / (name + ".json")))
            t.enable_truncation(max_length=128 if name == "mini" else 256)
            t.enable_padding()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            s = ort.InferenceSession(
                str(Path(directory) / (name + ".onnx")),
                opts,
                providers=["CPUExecutionProvider"],
            )
            self.models[name] = (t, s)

    def _run(self, name, batch):
        t, s = self.models[name]
        pack = t.encode_batch(batch)
        feed = {
            k: np.asarray([getattr(x, attr) for x in pack], np.int64)
            for k, attr in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        out = s.run(None, feed)[0]
        if name == "rank":
            return out.reshape(-1)
        v = (out * feed["attention_mask"][:, :, None]).sum(1, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)

    def embed(self, lines):
        order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
        vectors = np.empty((len(lines), 384), "f")
        for j in range(0, len(lines), 64):
            idx = order[j : j + 64]
            vectors[idx] = self._run("mini", [lines[i] for i in idx])
        return vectors

    def rank(self, q, lines):
        order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
        scores = np.empty(len(lines), "f")
        for j in range(0, len(lines), 32):
            idx = order[j : j + 32]
            scores[idx] = self._run("rank", [(q, lines[i]) for i in idx])
        return scores


def quantize(v):
    scale = np.max(np.abs(v), axis=1).clip(1e-9) / 127
    return np.rint(v / scale[:, None]).astype("i1"), scale.astype("f")


def shortlist(scores, ends, lexical=(), limit=64):
    take = np.argsort(-scores, kind="stable")[:limit].tolist()
    # Include at most 16 additional sentences intersecting lexical windows.
    extra = []
    for a, b in lexical:
        if a >= b:
            continue
        lo = max(0, int(np.searchsorted(ends, a, side="right")) - 1)
        hi = min(len(scores), int(np.searchsorted(ends, b)))
        extra.extend(range(lo, hi))
    return list(dict.fromkeys(take + sorted(extra, key=lambda j: -scores[j])[:16]))


def rerank(models, q, ends, scores, read, lexical=(), limit=64):
    candidates = shortlist(scores, ends, lexical, limit)
    unique = {}
    for i in candidates:
        s = read(int(ends[i]), int(ends[i + 1])).strip()
        if s:
            unique.setdefault(s, i)
    pairs = list(unique.items())
    if not pairs:
        return []
    logits = models.rank(q, list(unique))
    return [
        (int(ends[i]), int(ends[i + 1]), float(logits[j]))
        for j in np.argsort(-logits, kind="stable")
        for i in [pairs[j][1]]
    ]


PERSON = re.compile(
    r"^\s*(?:who\b|which (?:person|character|individual|employee|author)\b|what (?:person|character)\b)",
    re.I,
)
NAME = re.compile(r"\b[A-Z][a-z]{2,}\b")


def person_flags(lines):
    # English heuristic. A name-like capitalized word away from a sentence start.
    from collections import Counter

    words = [
        [m.group() for m in NAME.finditer(s.strip()) if m.start() > 0] for s in lines
    ]
    counts = Counter(w for row in words for w in row)
    return np.array([any(counts[w] <= 2 for w in row) for row in words], dtype=bool)


def preferred(scores, flags, question):
    if PERSON.search(question) and np.any(flags):
        return np.where(flags, scores, -np.inf)
    return scores


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


class Evidence:
    """Append-only sentence vectors plus UTF-8 for exact candidate text. `person_names` turns on an English heuristic
    for who/which-character questions whose best reranker logit is below zero: sentences with a capitalized word
    seen at most twice per read. It was tuned on NoLiMa (RESULTS.md §19) and may pick place names or miss frequent
    names, so it is off by default."""

    def __init__(self, models, person_names=False):
        self.models = models
        self.person_names = person_names
        self.parts = []
        self.pending = []            # read but not yet embedded: the index is built on the first search

    def append(self, text):
        """Queue text; embedding (~150 s per 1M tokens on CPU) waits until a question needs it, or `build()`."""
        if text:
            self.pending.append(text)

    def build(self):
        """Embed everything queued (each read stays its own block, as before)."""
        while self.pending:
            lines = sentences(self.pending.pop(0))
            if lines:
                self.add_lines(lines, self.models.embed(lines))

    def add_lines(self, lines, vectors):
        raw = [s.encode("utf-8") for s in lines]
        offsets = np.cumsum([0] + list(map(len, raw)), dtype=np.int64)
        codes, scale = quantize(vectors)
        self.parts.append((b"".join(raw), offsets, codes, scale, person_flags(lines)))

    def nbytes(self):
        return (sum(len(p[0]) + sum(x.nbytes for x in p[1:]) for p in self.parts)
                + sum(len(t.encode("utf-8")) for t in self.pending))

    def search(self, q, lexical="", limit=64, k=3):
        self.build()
        if not self.parts or not q.strip():
            return [], "empty", None
        query = self.models.embed([q])[0]
        candidates = {}
        for raw, off, codes, scale, flags in self.parts:
            scores = np.einsum("ij,j->i", codes, query, dtype=np.float32) * scale
            for i in np.argsort(-scores, kind="stable")[:limit]:
                s = raw[off[i] : off[i + 1]].decode()
                if s not in candidates or scores[i] > candidates[s][0]:
                    candidates[s] = (float(scores[i]), bool(flags[i]))
            if self.person_names and PERSON.search(q):
                subset = np.flatnonzero(flags)
                for i in subset[np.argsort(-scores[subset], kind="stable")[:limit]]:
                    s = raw[off[i] : off[i + 1]].decode()
                    candidates[s] = (float(scores[i]), True)
        dense = sorted(candidates, key=lambda s: -candidates[s][0])
        people = [s for s in dense if candidates[s][1]]
        pool = list(dict.fromkeys(dense[:limit] + sentences(lexical)[:16]))
        logits = self.models.rank(q, pool)
        order = np.argsort(-logits, kind="stable")
        best = float(logits[order[0]])
        if best >= 0:
            return [pool[i] for i in order[:k]], "cross", best
        if self.person_names and PERSON.search(q) and people:
            return people[:k], "person", best
        return dense[:k], "dense", best
