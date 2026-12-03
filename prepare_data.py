"""
Скачивает датасет через HF datasets (streaming) и токенизирует GPT-2 BPE (tiktoken) в .bin (uint16).

  pip install datasets tiktoken
  python prepare_data.py --dataset pg19 --max_tokens 300000000
  python prepare_data.py --dataset wikitext --max_tokens 120000000

PG19 — книги целиком, то есть реально длинные зависимости: лучший выбор для проверки памяти.
"""
import argparse, os
import numpy as np

SOURCES = {
    "pg19": ("emozilla/pg19", None, "text", "train", "validation"),
    "wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text", "train", "validation"),
    "tinystories": ("roneneldan/TinyStories", None, "text", "train", "validation"),
}


def dump(ds, field, enc, path, max_tokens):
    buf, n = [], 0
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        if max_tokens > 0:
            for ex in ds:
                ids = enc.encode_ordinary(ex[field]) + [enc.eot_token]
                buf.extend(ids); n += len(ids)
                if len(buf) > 1 << 22:
                    np.asarray(buf, dtype=np.uint16).tofile(f); buf = []
                if n >= max_tokens:
                    break
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(f)
    os.replace(tmp, path)
    print(f"{path}: {n/1e6:.1f}M tokens")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pg19", choices=list(SOURCES))
    ap.add_argument("--max_tokens", type=int, default=300_000_000)
    ap.add_argument("--val_tokens", type=int, default=5_000_000)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    import tiktoken
    from datasets import load_dataset
    enc = tiktoken.get_encoding("gpt2")
    name, sub, field, tr, va = SOURCES[a.dataset]
    os.makedirs(a.out, exist_ok=True)
    dump(load_dataset(name, sub, split=tr, streaming=True), field, enc, f"{a.out}/{a.dataset}_train.bin", a.max_tokens)
    dump(load_dataset(name, sub, split=va, streaming=True), field, enc, f"{a.out}/{a.dataset}_val.bin", a.val_tokens)
