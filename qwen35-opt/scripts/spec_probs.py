"""Compare token log-probabilities of llama-server with and without speculative decoding."""
import json, subprocess, sys, time, urllib.request
import os
S = os.environ["W"]  # work directory with build/, mix/, data/
SERVER = S + "/build/llama.cpp/build/bin/llama-server"
MODEL = S + "/mix/kvopt-2.74-mtp.gguf"
prompts = [json.loads(x)["prompt"] for x in open(S + "/data/gsm8k.jsonl")]
ids = [0, 5, 4]

def run(extra):
    srv = subprocess.Popen([SERVER, "-m", MODEL, "-c", "4096", "-t", "4", "--port", "8794", "--host", "127.0.0.1",
                            "-np", "1", *extra], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8794/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
        out = []
        for i in ids:
            body = {"prompt": prompts[i], "n_predict": 48, "temperature": 0, "top_k": 1, "n_probs": 5,
                    "cache_prompt": False}
            req = urllib.request.Request("http://127.0.0.1:8794/completion", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                out.append(json.load(r))
        return out
    finally:
        srv.terminate()
        srv.wait(timeout=30)

res = {"plain": run([]), "plain_again": run([]), "mtp": run(["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])}
json.dump(res, open(S + "/results/speed/spec_probs.json", "w"))
print("keys", list(res["plain"][0]["completion_probabilities"][0])[:8])
for name in ("plain_again", "mtp"):
    for k, i in enumerate(ids):
        a = res["plain"][k]["completion_probabilities"]
        b = res[name][k]["completion_probabilities"]
        diffs, first = [], None
        for pos, (x, y) in enumerate(zip(a, b)):
            xa = {t["id"]: t.get("logprob") for t in x.get("top_logprobs", [])}
            ya = {t["id"]: t.get("logprob") for t in y.get("top_logprobs", [])}
            common = set(xa) & set(ya)
            diffs.append(max((abs(xa[t] - ya[t]) for t in common), default=float("nan")))
            if x.get("id") != y.get("id"):
                first = pos
                break
        print(name, f"prompt {i}: first different token at {first}; max |dlogprob| per position:",
              " ".join(f"{d:.3f}" for d in diffs[:12]), f"| overall max {max(diffs):.3f}")
