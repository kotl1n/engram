"""Ask questions about a long file with a stock Hugging Face model:

    python -m engram --model Qwen/Qwen3.5-9B --file book.txt                       # interactive
    python -m engram --model Qwen/Qwen3.5-9B --file book.txt -q "Who is Yuki?" -q "Where is the map?"
"""

import argparse
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m engram", description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--file", nargs="+", required=True, help="text files, read in order")
    ap.add_argument("-q", "--question", action="append", help="ask and exit (repeatable); otherwise interactive")
    ap.add_argument("--context", type=int, default=0, help="tokens to plan for (default: the files + 4096)")
    ap.add_argument("--ram-gib", type=float, default=None, help="host RAM budget for the cache")
    ap.add_argument("--vram-gib", type=float, default=None, help="GPU memory left after the weights")
    ap.add_argument("--no-replay", action="store_true", help="always answer from the whole cache")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--compact", action="store_true", help="compact the lexical archive after reading")
    ap.add_argument("--semantic-dir", help="directory containing MiniLM and MS MARCO ONNX files")
    ap.add_argument("--records", choices=["kv"], help="exact lookup of 'KEY name = value' lines, asked as 'GET name'")
    ap.add_argument("--semantic-top-k", type=int, default=3)
    ap.add_argument("--person-names", action="store_true",
                    help="with --semantic-dir: rare-name heuristic for who/which-character questions (tuned on NoLiMa)")
    a = ap.parse_args(argv)
    if a.no_replay and (a.records or a.semantic_dir):
        ap.error("--no-replay is incompatible with --records and --semantic-dir")

    from engram.session import Session, load_model, _tokenizer

    text = "\n\n".join(open(f, encoding="utf-8", errors="replace").read() for f in a.file)
    context = a.context or len(_tokenizer(a.model).encode(text, add_special_tokens=False)) + 4096
    t0 = time.perf_counter()
    model, tok = load_model(a.model, context + 1024)
    s = Session(model, tok, context, ram_gib=a.ram_gib, vram_gib=a.vram_gib, replay=not a.no_replay,
                semantic_dir=a.semantic_dir, records=a.records, semantic_top_k=a.semantic_top_k,
                person_names=a.person_names)
    n = s.read(text)
    if a.compact:
        s.freeze()
    mem = s.memory()
    print(f"  lexical {mem['token_archive_mib']} MiB; semantic {mem['semantic_payload_mib']} MiB (payload only)",
          file=sys.stderr)
    print(f"{a.model}: {n} tokens; cache {mem['cache_ram_gib']} GiB RAM (stock KV: {mem['full_kv_gib']} GiB); "
          f"loaded in {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    for note in s.plan.notes:
        print("  plan:", note, file=sys.stderr)

    def ask(q):
        r = s.ask(q, a.max_new_tokens)
        print(r.text)
        print(f"  [{r.path}, coverage {r.coverage:.2f}, {r.seconds:.1f} s]", file=sys.stderr)

    if a.question:
        for q in a.question:
            ask(q)
        return
    print("Ask about the file (empty line to quit). The first answer from the whole cache prefills it once.",
          file=sys.stderr)
    for line in sys.stdin:
        if not line.strip():
            break
        ask(line.strip())


if __name__ == "__main__":
    main()
