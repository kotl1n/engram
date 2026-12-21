"""One object for long-context question answering with a stock Hugging Face model: read a long document (a book, a
codebase, a chat log), then ask questions about it. Everything is chosen automatically:

- the planner (`engram.plan`) picks the offload settings for the model, the context, the RAM and the GPU;
- the document is prefilled once into the paged low-bit cache (`OffloadCache`); every question starts from that
  state (`snapshot` / `restore`), so asking costs only the question and the answer;
- a token-ID archive of the document (`engram.replay.TokenBank`, 2-4 bytes per token) answers lookups: when the
  question's rare words occur together in one window, the model re-reads just that window exactly and answers from
  it; otherwise, or when it says the answer is not there, the answer comes from the full cache
  (`engram.replay.prefer_replay`, RESULTS.md §17-18).

    from engram.session import Session
    s = Session.load("Qwen/Qwen3.5-9B", context=300_000)
    s.read(open("book.txt").read())
    print(s.ask("Who killed the captain?").text)
"""

import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

from engram.hf_offload import OffloadCache, cache_argument, cache_state, load_cache, prefill, restore, snapshot
from engram.plan import extend_context, plan
from engram.replay import prefer_replay, ABSTAIN
from engram.fast_doc import ReplayDocument
from engram.frozen_doc import Frozen
from engram.records import Records

_DOC, _QUESTION = "\x00ENGRAM_DOCUMENT\x00", "\x00ENGRAM_QUESTION\x00"


def load_model(name, context, device=0):
    """A model ready for `context` tokens: static YaRN past its trained length, bf16, SDPA. Qwen4's per-layer
    n-gram table (~41 GB) stays in host RAM; everything else goes to the GPU. Returns (model, tokenizer)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = extend_context(AutoConfig.from_pretrained(name), context)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    # The math SDPA backend would materialize the full attention matrix of a long prefill.
    torch.backends.cuda.enable_math_sdp(False)
    if getattr(tc, "ple_layer_ids", None):
        m = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
        tables = [(mod, mod.ngram_embedding) for mod in m.modules() if hasattr(mod, "ngram_embedding")]
        for mod, _ in tables:
            del mod.ngram_embedding
        m.to(f"cuda:{device}")
        for mod, emb in tables:
            mod.ngram_embedding = emb
    else:
        try:
            m = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", device_map={"": device})
        except ImportError:                                                     # no accelerate
            m = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").to(f"cuda:{device}")
    return m.eval(), _tokenizer(name)


def _tokenizer(name):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception:                       # Qwen4 ships its fast tokenizer under tokenizer-compat/
        from huggingface_hub import snapshot_download
        from transformers import PreTrainedTokenizerFast

        root = snapshot_download(name, allow_patterns=["tokenizer*", "tokenizer-compat/*", "*.json"])
        return PreTrainedTokenizerFast(tokenizer_file=os.path.join(root, "tokenizer-compat", "tokenizer.json"))


@dataclass
class Answer:
    text: str
    path: str                 # "replay" (exact re-read of one window) or "engram" (the whole cached document)
    coverage: float           # share of the question's rare-word weight found in the replay window
    seconds: float
    replay_text: str = None   # what replay said when the router rejected it


class Session:
    def __init__(self, model, tokenizer, context, ram_gib=None, vram_gib=None, replay=True, width=2048,
                 threshold=0.4, step=8192, system=None, options=None, *,
                 semantic_dir=None, records=None, semantic_top_k=3, person_names=False, verbose=False):
        self.model, self.tok, self.context = model, tokenizer, context
        self.replay, self.width, self.threshold, self.step = replay, width, threshold, step
        self.verbose = verbose                # report prefill progress on stderr
        self.plan = plan(model.config, context + 1024, ram_gib=ram_gib, vram_gib=vram_gib)
        self.options = dict(self.plan.options if options is None else options)
        self.cache = OffloadCache(model, **self.options)
        self.system = system
        self.head, self.between, self.tail = self._template(system)
        self.head_ids = self._encode(self.head)
        self.doc = ReplayDocument(model.config.get_text_config().vocab_size)
        if not 1 <= semantic_top_k <= 16:
            raise ValueError("semantic_top_k must be within [1,16]")
        self.semantic_top_k = semantic_top_k
        if not replay and (records or semantic_dir):
            raise ValueError("semantic and record modes require replay")
        self.evidence = None
        self.records = Records(records) if records else None
        if semantic_dir is not None:
            from engram.semantic import Evidence, Models
            self.evidence = Evidence(Models(semantic_dir), person_names=person_names)
        self.fed = 0                          # how many of them are in the cache
        self.state = None
        eos = model.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
        end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(end, int) and end != tokenizer.unk_token_id:
            self.stop.add(end)

    @classmethod
    def load(cls, name, context, **kwargs):
        model, tok = load_model(name, context + 1024)
        return cls(model, tok, context, **kwargs)

    def _encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def _template(self, system):
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": _DOC + "\n\n" + _QUESTION}]
        try:
            s = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except Exception:
            s = None
        if not s or _DOC not in s:            # base models: plain text
            s = _DOC + "\n\n" + _QUESTION + "\nAnswer:"
        head, rest = s.split(_DOC)
        between, tail = rest.split(_QUESTION)
        return head, between, tail

    def read(self, text):
        """Append text to the document. It is prefilled into the cache before the next question."""
        ids = self._encode(text)
        if len(self.head_ids) + len(self.doc) + len(ids) > self.context:
            raise ValueError(f"the document would exceed context={self.context} tokens")
        if isinstance(self.doc, Frozen):
            self.doc = self.doc.thaw()
        # Each read is a complete chunk for sentence and record boundaries.
        if self.evidence is not None:
            self.evidence.append(text)
        if self.records is not None:
            self.records.append(text)
        self.doc.extend(ids)
        return len(ids)

    def freeze(self):
        """Compact the document's lexical archive. A later read expands it again."""
        if len(self.doc) and not isinstance(self.doc, Frozen):
            self.doc = Frozen(self.doc.data[:len(self.doc)], len(self.doc.freq))
        return self.doc.nbytes()

    def save(self, path):
        """Write the read document to `path` once it is in the cache (prefilling it now if needed), so that
        `Session.open` can answer from it later without reading it again. About the cache's RAM size on disk
        (Qwen3.5-9B: ~6 GB per 1M tokens), plus the token archive and, if built, the sentence index."""
        self._sync()
        ev = self.evidence
        torch.save(dict(version=1, context=self.context, system=self.system, options=self.options,
                        head=self.head_ids, doc=torch.tensor(self.doc.since(0), dtype=torch.int64),
                        cache=cache_state(self.cache),
                        records=None if self.records is None else {k: sorted(v) for k, v in self.records.values.items()},
                        evidence=None if ev is None else dict(
                            parts=[[torch.frombuffer(bytearray(x), dtype=torch.uint8) if isinstance(x, bytes)
                                    else torch.as_tensor(x) for x in p] for p in ev.parts],
                            pending=list(ev.pending))), path)

    @classmethod
    def open(cls, path, model, tokenizer, **kwargs):
        """A Session over a document written by `save`, for the same model. Keyword arguments as for the
        constructor (e.g. `semantic_dir=`, needed to search a saved sentence index); the context, the system
        prompt and the cache options come from the file."""
        saved = torch.load(path, weights_only=True, mmap=True)           # tensors and plain values only: no code runs
        if saved.get("version") != 1:
            raise ValueError("not a saved Engram session")
        if saved["records"] is not None:
            kwargs.setdefault("records", "kv")
        s = cls(model, tokenizer, saved["context"], system=saved["system"], options=saved["options"], **kwargs)
        if s.head_ids != saved["head"]:
            raise ValueError("the tokenizer or chat template differs from the one the document was saved with")
        load_cache(s.cache, saved["cache"], model.device)
        s.doc.extend(saved["doc"].numpy())
        s.fed = len(s.doc)
        if s.records is not None and saved["records"]:
            for k, v in saved["records"].items():
                s.records.values[k].update(v)
        if s.evidence is not None and saved["evidence"] is not None:
            s.evidence.parts = [(p[0].numpy().tobytes(), *(x.numpy() for x in p[1:]))
                                for p in saved["evidence"]["parts"]]
            s.evidence.pending = list(saved["evidence"]["pending"])
        with torch.inference_mode():
            s.state = snapshot(s.cache)
        return s

    def lookup(self, question):
        """Return (status, value) for the explicitly supplied record schema."""
        return self.records.ask(question) if self.records else ("fallback", None)

    @torch.inference_mode()                  # one mode for prefill, answers and restores: tensors may be swapped
    def _sync(self):
        if self.state is not None and self.fed == len(self.doc):
            return
        if self.state is not None:
            restore(self.cache, self.state)
        new = (self.head_ids if self.fed == 0 else []) + self.doc.since(self.fed)
        t0, block = time.perf_counter(), 1 << 16
        for start in range(0, len(new), block):         # one prefill call per block, to report progress
            prefill(self.model, torch.tensor([new[start:start + block]], device=self.model.device), self.cache,
                    step=self.step)
            if self.verbose:
                done = min(start + block, len(new))
                print(f"\r  prefill {done}/{len(new)} tokens, {time.perf_counter() - t0:.0f} s", end="",
                      file=sys.stderr, flush=True)
        if self.verbose and new:
            print(file=sys.stderr)
        self.fed = len(self.doc)
        self.state = snapshot(self.cache)

    @torch.inference_mode()
    def _generate(self, cache, ids, max_new_tokens):
        kw = cache_argument(self.model, cache)
        logits = self.model(torch.tensor([ids], device=self.model.device), **kw, use_cache=True,
                            logits_to_keep=1).logits[:, -1]
        out = []
        for _ in range(max_new_tokens):
            t = int(logits.argmax())
            if t in self.stop:
                break
            out.append(t)
            logits = self.model(torch.tensor([[t]], device=self.model.device), **kw, use_cache=True,
                                logits_to_keep=1).logits[:, -1]
        return self.tok.decode(out, skip_special_tokens=True).strip()

    def ask(self, question, max_new_tokens=256):
        """Answer `question` about everything read so far. The cache is left as it was before the question."""
        from transformers import DynamicCache

        t0 = time.perf_counter()
        status, value = self.lookup(question)
        if status != "fallback":
            return Answer(value if status == "found" else status, "record/" + status,
                          1.0 if status == "found" else 0.0, time.perf_counter()-t0)
        suffix = self._encode(self.between + question + self.tail)
        coverage, replay_text = 0.0, None
        if self.replay and self.doc and len(suffix) <= self.width // 2:
            q = np.array(self._encode(" " + question))
            _, ids, ranges, coverage = self.doc.route(suffix, q, self.width, self.threshold, include_tail=True)
            # 1. Lexical replay: the question's rare words occur together in one window (codes, names, log lines).
            if coverage >= self.threshold:
                replay_text = self._generate(DynamicCache(config=self.model.config), self.head_ids + ids.tolist(),
                                             max_new_tokens)
                if prefer_replay(coverage, replay_text, self.threshold):
                    return Answer(replay_text, "replay", coverage, time.perf_counter() - t0)
            # 2. Sentence retrieval (opt-in): only when the words were not found together, or replay said no answer.
            if self.evidence is not None and len(self.doc) + len(suffix) > self.width:
                history_size = sum(b - a for a, b in ranges[:-1])     # lexical history only, never the question
                context = self.tok.decode(ids[:history_size].tolist(), skip_special_tokens=True) if history_size else ""
                parts, method, score = self.evidence.search(question, context, k=self.semantic_top_k)
                snippet = self._encode("\n".join(parts)) if parts else []
                if (method in ("person", "cross") and snippet and
                        len(snippet) + len(suffix) <= min(self.width, self.context - len(self.head_ids))):
                    text = self._generate(DynamicCache(config=self.model.config), self.head_ids + snippet + suffix,
                                          max_new_tokens)
                    if text and not ABSTAIN.search(text):
                        return Answer(text, "semantic/" + method, coverage, time.perf_counter() - t0)
                    replay_text = replay_text or text
        self._sync()
        try:
            text = self._generate(self.cache, suffix, max_new_tokens)
        finally:
            with torch.inference_mode():
                restore(self.cache, self.state)
        return Answer(text, "engram", coverage, time.perf_counter() - t0, replay_text)

    def memory(self):
        """Host RAM of the paged archive (planner estimate), the stock bf16 KV for comparison, and the replay archive."""
        return dict(tokens=len(self.head_ids) + len(self.doc), cache_ram_gib=self.plan.ram_gib,
                    full_kv_gib=self.plan.full_kv_gib, token_archive_mib=round(self.doc.nbytes() / 2**20, 3),
                    semantic_payload_mib=round(self.evidence.nbytes()/2**20,3) if self.evidence is not None else 0.0)
