"""Reading and generation speed with a long context, through llama-server.

usage: long_server.py SERVER MODEL mmlu.jsonl [--tokens 16000] [--new 64] -- SERVER_ARGS...
The prompt is the first TOKENS tokens of the MMLU questions written one after another.
"""
import json, subprocess, sys, time, urllib.request


def post(path, body=None, timeout=3600):
    req = urllib.request.Request("http://127.0.0.1:8794" + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def opt(argv, name, default):
    return int(argv[argv.index(name) + 1]) if name in argv else default


argv, extra = sys.argv[1:], []
if "--" in argv:
    argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
server, model, data = argv[:3]
tokens, new = opt(argv, "--tokens", 16000), opt(argv, "--new", 64)
text = ""
for line in open(data):
    text += json.loads(line)["ctx"]
    if len(text) > 6 * tokens:
        break
srv = subprocess.Popen([server, "-m", model, "-c", str(tokens + new + 512), "-np", "1", "--host", "127.0.0.1",
                        "--port", "8794", *extra], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(2400):
        time.sleep(0.5)
        if srv.poll() is not None:
            raise SystemExit("error: server exited")
        try:
            post("/health", timeout=2)
            break
        except OSError:
            pass
    ids = post("/tokenize", {"content": text, "parse_special": True})["tokens"][:tokens]
    t = post("/completion", {"prompt": ids, "n_predict": new, "temperature": 0, "top_k": 1,
                             "ignore_eos": True, "cache_prompt": False})["timings"]
    print(f"context {t['prompt_n']} tokens: reading {t['prompt_per_second']:.1f} tok/s, "
          f"generation {t['predicted_per_second']:.2f} tok/s")
finally:
    srv.terminate()
    srv.wait(timeout=60)
