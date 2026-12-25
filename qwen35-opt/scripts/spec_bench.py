"""Greedy generation speed through llama-server, with and without speculative decoding.

Every configuration starts its own server, generates the same prompts one after another
and reports decode tok/s, total wall time, draft acceptance, and whether the output text
is identical to the first (non-speculative) configuration.

usage: spec_bench.py SERVER MODEL.gguf prompts.jsonl OUT.json [--n 12] [--max-new 200]
"""
import argparse, json, os, subprocess, sys, time, urllib.request

CONFIGS = [
    ("plain", []),
    ("mtp", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]),
    ("ngram", ["--spec-type", "ngram-mod"]),
    ("mtp2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
    ("mtp6", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "6"]),
    ("mtp+ngram", ["--spec-type", "draft-mtp,ngram-mod", "--spec-draft-n-max", "3"]),
]


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("model")
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--configs", default="plain,mtp,ngram")
    a = ap.parse_args()
    prompts = [json.loads(x)["prompt"] for x in open(a.prompts)][: a.n]
    results, first = {}, None
    for name, extra in CONFIGS:
        if name not in a.configs.split(","):
            continue
        log = open(f"{a.out}.{name}.log", "w")
        srv = subprocess.Popen([a.server, "-m", a.model, "-c", "4096", "-t", "4", "--port", str(a.port),
                                "--host", "127.0.0.1", "-np", "1", *extra], stdout=log, stderr=log)
        try:
            for _ in range(600):
                time.sleep(0.5)
                if srv.poll() is not None:
                    raise RuntimeError(f"server exited, see {log.name}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
            texts, toks, ms, drafted, accepted, t0 = [], 0, 0.0, 0, 0, time.time()
            for p in prompts:
                r = post(a.port, "/completion", {"prompt": p, "n_predict": a.max_new, "temperature": 0,
                                                 "top_k": 1, "cache_prompt": False})
                tm = r["timings"]
                texts.append(r["content"])
                toks += tm["predicted_n"]
                ms += tm["predicted_ms"]
                drafted += tm.get("draft_n", 0)
                accepted += tm.get("draft_n_accepted", 0)
            results[name] = {"tok_per_s": 1000 * toks / ms, "tokens": toks, "wall_s": time.time() - t0,
                             "draft_n": drafted, "accepted": accepted}
            if first is None:
                first = texts
            results[name]["identical_to_first"] = sum(x == y for x, y in zip(first, texts))
            # characters shared with the first configuration before the texts part ways
            results[name]["common_prefix"] = [len(os.path.commonprefix([x, y])) for x, y in zip(first, texts)]
            results[name]["texts"] = texts
            results[name]["n_prompts"] = len(prompts)
            print(name, json.dumps({k: v for k, v in results[name].items() if k != "texts"}), flush=True)
        except Exception as e:  # record the failure and go on with the next configuration
            results[name] = {"error": str(e)}
            print(name, "ERROR", e, flush=True)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
