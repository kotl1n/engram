"""
RULER-подобные синтетические задачи на длинном контексте (по мотивам RULER, Hsieh et al. 2024;
не официальный набор: свои генераторы, наполнитель — книги PG19).

Задачи:
  passkey         пароль из 5 цифр, повторён дважды (как в convert_hf.py eval --passkey)
  niah_single     одна иголка «магическое число для KEY», вопрос о ней
  niah_multikey   4 иголки с разными ключами, спрашивают одну (остальные — отвлекающие)
  niah_multivalue 4 иголки с одним ключом, нужно назвать все 4 значения
  niah_multiquery 4 иголки, спрашивают 2 ключа сразу
  vt              отслеживание переменных: цепочка из 3 присваиваний + отвлекающая цепочка

Оценка teacher-forced: элемент ответа засчитан, если все его токены — argmax модели при
правильном префиксе. Счёт задачи — доля верных элементов.

Варианты: full (исходная модель), engram, oracle (чанки с нужными иголками ставятся первыми,
первые reread_k перечитываются), и они же без перечитывания (суффикс _norr) или без слотов
энграмм, только с перечитыванием (суффикс _noslots), с совместным перечитыванием выбранных чанков (суффикс _joint).
Диагностика: lowloc, allrr.

  python ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin \
      --ctx 4096 16384 --n 10 --mem_bias zero
"""
import argparse, json, os, time
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import torch

from convert_hf import load, oracle_router

WORDS = ("apple river castle violin tiger garden marble rocket lantern harbor falcon meadow pepper "
         "silver canyon orchid thunder island copper dragon walnut glacier saddle comet velvet "
         "anchor bamboo cactus dolphin ember fossil granite hammock iris jasmine kettle lagoon "
         "magnet nectar oyster pebble quartz raven sparrow tulip umbrella valley willow zephyr").split()

TRAIN_WORDS = ("amber beacon cedar desert engine forest garnet helmet icicle jungle kayak lemon "
               "mirror noodle olive palace quiver ribbon summit temple urchin vessel walrus xenon "
               "yarrow zircon acorn bridge cloud diamond eclipse feather geyser horizon ivory jigsaw "
               "kernel lotus maple nebula opal prism quail redwood sapphire timber vortex whistle yonder zenith").split()


def _head_logits(m, h):
    """Project already-normalized hidden states h without double-applying m.norm."""
    return m.lm_head(h) if m.lm_head is not None else h @ m.embed_tokens.weight.T


class Builder:
    """Собирает последовательность: наполнитель + иголки на заданных глубинах + вопрос + ответ."""

    def __init__(self, tok, data, g):
        self.tok, self.data, self.g = tok, data, g

    def enc(self, s):
        return self.tok.encode(s).ids

    depth = (0.05, 0.85)  # где в наполнителе лежат иголки (доля); обучение может ставить ближе к вопросу

    def build(self, ctx, needles, question, answer_items, sep=","):
        """needles: список (текст, нужна ли оракулу). answer_items: элементы ответа через sep."""
        nt = [self.enc(" " + t + " ") for t, _ in needles]
        q = self.enc(" " + question)
        ans, spans = [], []
        for i, it in enumerate(answer_items):
            if i:
                ans += self.enc(sep)
            t = self.enc(" " + it)
            spans.append((len(ans), len(ans) + len(t)))
            ans += t
        n_fill = ctx - sum(map(len, nt)) - len(q) - len(ans)
        if n_fill <= 0:
            raise ValueError(f"ctx={ctx} too small for prompt+needles ({ctx - n_fill} tokens)")
        if len(self.data) <= n_fill + 1:
            raise ValueError(f"data length {len(self.data)} too small for n_fill={n_fill}")
        s0 = int(self.g.integers(0, len(self.data) - n_fill - 1))
        fill = self.data[s0:s0 + n_fill].astype(np.int64).tolist()
        # иголки в порядке следования, на глубинах 5%..85% наполнителя
        cuts = sorted(int(x) for x in self.g.uniform(*self.depth, len(nt)) * n_fill)
        seq, pos, last = [], [], 0
        for (t, need), c in zip(zip(nt, [n for _, n in needles]), cuts):
            seq += fill[last:c]
            pos.append((len(seq), len(seq) + len(t), need))
            seq += t
            last = c
        seq += fill[last:] + q
        a0 = len(seq)
        seq += ans
        return seq, a0, spans, pos


SIMPLE = None  # set_simple(): значения и имена из одного токена (для маленьких моделей с нуля)


def set_simple(encode):
    """encode(str) -> list ids. Числа 100..999 и слова, которые в токенизаторе — один токен."""
    global SIMPLE
    SIMPLE = dict(nums=[str(i) for i in range(100, 1000) if len(encode(f" {i}")) == 1],
                  words=[w for w in WORDS if len(encode(" " + w)) == 1],
                  train_words=[w for w in TRAIN_WORDS if len(encode(" " + w)) == 1])


def num(g):
    if SIMPLE:
        return SIMPLE["nums"][int(g.integers(0, len(SIMPLE["nums"])))]
    return str(int(g.integers(1_000_000, 9_999_999)))


def task(name, b: Builder, ctx, g, split: str = "eval"):
    if split not in ("eval", "train"):
        raise ValueError(f"Unknown split: {split}")
    if SIMPLE:
        word_pool = SIMPLE["train_words"] if split == "train" else SIMPLE["words"]
    else:
        word_pool = TRAIN_WORDS if split == "train" else WORDS
    if name == "passkey":
        key = num(g) if SIMPLE else str(int(g.integers(10000, 99999)))
        return b.build(ctx, [(f"The secret pass key is {key}. Remember it: {key}.", True)],
                       "What is the secret pass key? The secret pass key is", [key])
    keys = list(g.choice(word_pool, 4, replace=False))
    mn = "One of the special magic numbers for {} is: {}."
    if name == "niah_single":
        v = num(g)
        return b.build(ctx, [(mn.format(keys[0], v), True)],
                       f"What is the special magic number for {keys[0]} mentioned in the provided text? "
                       f"The special magic number for {keys[0]} mentioned in the provided text is", [v])
    if name == "niah_multikey":
        vs = [num(g) for _ in keys]
        need = int(g.integers(0, 4))
        nd = [(mn.format(k, v), i == need) for i, (k, v) in enumerate(zip(keys, vs))]
        return b.build(ctx, nd, f"What is the special magic number for {keys[need]} mentioned in the provided text? "
                       f"The special magic number for {keys[need]} mentioned in the provided text is", [vs[need]])
    if name == "niah_multivalue":
        vs = [num(g) for _ in range(4)]
        return b.build(ctx, [(mn.format(keys[0], v), True) for v in vs],
                       f"What are all the special magic numbers for {keys[0]} mentioned in the provided text? "
                       f"The special magic numbers for {keys[0]} mentioned in the provided text are", vs)
    if name == "niah_multiquery":
        vs = [num(g) for _ in keys]
        nd = [(mn.format(k, v), i < 2) for i, (k, v) in enumerate(zip(keys, vs))]
        order = list(g.permutation(4))
        nd = [nd[i] for i in order]
        return b.build(ctx, nd, f"What are all the special magic numbers for {keys[0]} and {keys[1]} mentioned in the "
                       f"provided text? The special magic numbers for {keys[0]} and {keys[1]} mentioned in the provided text are",
                       [vs[0], vs[1]])
    if name == "vt":
        if SIMPLE:
            names = list(g.choice(word_pool, 6, replace=False))
        else:
            seen = set()
            names = []
            alpha = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            while len(names) < 6:
                cand = "".join(g.choice(alpha, 5))
                if cand not in seen:
                    seen.add(cand)
                    names.append(cand)
        v, vd = num(g), num(g)
        chain = [(f"VAR {names[0]} = {v}.", True), (f"VAR {names[1]} = VAR {names[0]}.", True),
                 (f"VAR {names[2]} = VAR {names[1]}.", True)]
        dist = [(f"VAR {names[3]} = {vd}.", False), (f"VAR {names[4]} = VAR {names[3]}.", False),
                (f"VAR {names[5]} = VAR {names[4]}.", False)]
        # цепочки перемешаны, но внутри цепочки порядок сохраняется
        mix, i, j = [], 0, 0
        while i < 3 or j < 3:
            if j >= 3 or (i < 3 and g.random() < 0.5):
                mix.append(chain[i]); i += 1
            else:
                mix.append(dist[j]); j += 1
        return b.build(ctx, mix, f"Find all variables that are assigned the value {v} in the text above. "
                       f"Answer: According to the chain of variable assignments in the text above, 3 variables are "
                       f"assigned the value {v}, they are:", names[:3])
    raise ValueError(name)


@torch.no_grad()
def score(m, x, a0, spans, variant, forced):
    if variant == "full":
        hid = m.forward_plain(x, return_hidden=True)[0]
    elif variant == "lowloc":   # нижние W слоёв — только окно, верхние — полный контекст (точные K/V)
        hid = m.forward_plain(x, return_hidden=True, local_below=m.c.write_layer)[0]
    elif variant == "allrr":    # в памяти все старые чанки, все перечитаны (K/V в локальном контексте)
        c = m.c
        saved = (c.reread_k, c.route_every)
        c.reread_k, c.route_every = 10 ** 6, 0

        def allc(qr, sig, n_valid):
            I = sig.shape[1]
            idx = torch.arange(I, device=sig.device).flip(0)[None, None].expand(1, qr.shape[1], I)
            lp = torch.where(idx < n_valid[None, :, None], 0.0, float("-inf"))
            return idx, lp
        try:
            hid = m(x, return_hidden=True, route_override=allc)
        finally:
            c.reread_k, c.route_every = saved
    elif variant in ("engram", "oracle"):
        hid = m(x, return_hidden=True, route_override=oracle_router(m, forced) if variant == "oracle" else None)
    else:
        raise ValueError(f"Unknown variant base: {variant}")
    end = a0 + spans[-1][1]
    pred = _head_logits(m, hid[0, a0 - 1:end - 1]).argmax(-1).tolist()
    gold = x[0, a0:end].tolist()
    return sum(pred[s:e] == gold[s:e] for s, e in spans) / len(spans)


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter"); ap.add_argument("--data", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096, 16384]); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--tasks", nargs="+", default=["niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"])
    ap.add_argument("--variants", nargs="+", default=["full", "engram", "oracle", "engram_norr", "oracle_norr"])
    ap.add_argument("--mem_bias"); ap.add_argument("--route_every", type=int); ap.add_argument("--reread_k", type=int)
    ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    m = load(SimpleNamespace(model=a.model, adapter=a.adapter, device=a.device, mem_bias=a.mem_bias, route_every=a.route_every,
                         reread_k=a.reread_k))
    rr0 = m.c.reread_k
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    C = m.c.chunk
    table = {}
    with (open(a.out, "a", encoding="utf-8") if a.out else nullcontext()) as out:
        for ctx in a.ctx:
            for tname in a.tasks:
                g = np.random.default_rng([a.seed, ctx, a.tasks.index(tname)])
                b = Builder(tok, data, g)
                acc = {v: 0.0 for v in a.variants}
                _sync(a.device); t0 = time.perf_counter()
                try:
                    for _ in range(a.n):
                        seq, a0, spans, pos = task(tname, b, ctx, g, split="eval")
                        seq = seq + [0] * ((-len(seq)) % C)
                        x = torch.tensor(seq, device=a.device)[None]
                        forced = sorted({p // C for s, e, need in pos if need for p in (s, e - 1)})
                        for v in a.variants:
                            m.c.reread_k = 0 if "_norr" in v else rr0
                            m.joint_reread = "_joint" in v
                            m.no_slots = "_noslots" in v
                            base = v.replace("_joint", "").replace("_norr", "").replace("_noslots", "")
                            acc[v] += score(m, x, a0, spans, base, forced)
                finally:
                    m.c.reread_k, m.no_slots, m.joint_reread = rr0, False, False
                _sync(a.device)
                rec = dict(task=tname, ctx=ctx, n=a.n, adapter=a.adapter, mem_bias=m.c.mem_bias, reread_k=rr0,
                           **{v: round(acc[v] / a.n, 3) for v in a.variants}, sec=round(time.perf_counter() - t0, 1))
                print(json.dumps(rec), flush=True)
                if out:
                    out.write(json.dumps(rec) + "\n"); out.flush()
                table[(tname, ctx)] = rec
    print("\n| задача | ctx | " + " | ".join(a.variants) + " |")
    print("|---|---|" + "---|" * len(a.variants))
    for (tname, ctx), r in table.items():
        print(f"| {tname} | {ctx} | " + " | ".join(f"{r[v]:.2f}" for v in a.variants) + " |")
    print("RULER_DONE", flush=True)


if __name__ == "__main__":
    main()
