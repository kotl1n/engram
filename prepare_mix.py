"""
Смешанный корпус для сравнения архитектур на разных доменах: веб (FineWeb-Edu), Python-код
(codeparrot-clean), диалоги (SmolTalk, формат "User: ... / Assistant: ..."). GPT-2 BPE (tiktoken), uint16.

Пишет:
  data/mix_train.bin            — документы трёх доменов вперемешку (доли --weights)
  data/mix_val_{web,code,chat}.bin — отложенные документы каждого домена (первые документы потока)
  data/mix_val.bin              — три валидации подряд

  python prepare_mix.py --train_tokens 1500000000 --val_tokens 3000000
"""
import argparse, os
import numpy as np

SOURCES = {
    "web": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
    "code": ("codeparrot/codeparrot-clean", None, "train", "content"),
    "chat": ("HuggingFaceTB/smoltalk", "all", "train", "messages"),
}


def to_text(dom, ex, field):
    if dom != "chat":
        return ex.get(field) or ""
    parts = []
    for m in (ex.get(field) or ()):
        role = m.get("role", "user")
        role = {"user": "User", "assistant": "Assistant", "system": "System"}.get(role, role)
        content = (m.get("content") or "").strip()
        if content:
            parts.append(f"{role}: {content}")
    return "\n\n".join(parts)


def docs(dom, enc, seed=0, batch=256):
    """Поток документов домена в виде списков id (с <|endoftext|> в конце)."""
    from datasets import load_dataset
    name, sub, split, field = SOURCES[dom]
    ds = load_dataset(name, sub, split=split, streaming=True).shuffle(seed=seed, buffer_size=10_000)
    buf = []
    for ex in ds:
        t = to_text(dom, ex, field)
        if t:
            buf.append(t)
        if len(buf) == batch:
            for ids in enc.encode_ordinary_batch(buf, num_threads=16):
                yield ids + [enc.eot_token]
            buf = []
    if buf:
        for ids in enc.encode_ordinary_batch(buf, num_threads=16):
            yield ids + [enc.eot_token]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_tokens", type=int, default=1_500_000_000)
    ap.add_argument("--val_tokens", type=int, default=3_000_000, help="на каждый домен")
    ap.add_argument("--weights", type=float, nargs=3, default=[0.6, 0.25, 0.15], help="web code chat")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(a.out, exist_ok=True)
    doms = list(SOURCES)
    w_arr = np.asarray(a.weights, dtype=np.float64)
    if np.any(w_arr < 0) or w_arr.sum() <= 0:
        raise ValueError(f"--weights must be non-negative with positive sum, got {a.weights}")
    w_arr = w_arr / w_arr.sum()
    gens = {d: docs(d, enc, seed=a.seed) for d in doms}
    # валидация: первые документы перемешанного потока каждого домена
    vals = []
    for d in doms:
        n, out = 0, []
        while n < a.val_tokens:
            try:
                ids = next(gens[d])
            except StopIteration:
                break
            out.append(np.asarray(ids, np.uint16)); n += len(ids)
        v = np.concatenate(out) if out else np.zeros(0, dtype=np.uint16)
        vpath = f"{a.out}/mix_val_{d}.bin"
        v.tofile(vpath + ".tmp"); os.replace(vpath + ".tmp", vpath)
        vals.append(v)
        print(f"val {d}: {n/1e6:.1f}M tokens", flush=True)
    mv_path = f"{a.out}/mix_val.bin"
    (np.concatenate(vals) if vals else np.zeros(0, dtype=np.uint16)).tofile(mv_path + ".tmp")
    os.replace(mv_path + ".tmp", mv_path)
    # обучение: домен каждого следующего документа — пропорционально оставшейся квоте токенов
    quota = {d: float(w) * a.train_tokens for d, w in zip(doms, w_arr)}
    got = {d: 0 for d in doms}
    g = np.random.default_rng(a.seed)
    buf, n = [], 0
    tr_path = f"{a.out}/mix_train.bin"
    with open(tr_path + ".tmp", "wb") as f:
        while n < a.train_tokens:
            left = np.array([max(quota[d] - got[d], 0) for d in doms])
            if left.sum() <= 0:
                break
            d = doms[int(g.choice(3, p=left / left.sum()))]
            try:
                ids = next(gens[d])
            except StopIteration:
                quota[d] = got[d]; continue
            buf.extend(ids); got[d] += len(ids); n += len(ids)
            if len(buf) > 1 << 22:
                np.asarray(buf, np.uint16).tofile(f); buf = []
                print(f"train {n/1e6:.0f}M " + " ".join(f"{d}={got[d]/1e6:.0f}M" for d in doms), flush=True)
        if buf:
            np.asarray(buf, np.uint16).tofile(f)
    os.replace(tr_path + ".tmp", tr_path)
    print("MIX_DONE", {d: round(got[d] / 1e6, 1) for d in doms}, flush=True)


if __name__ == "__main__":
    main()
