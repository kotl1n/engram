"""HumanEval through llama-server: greedy, one problem at a time.

Every finished problem is appended to OUT (format of score_code.py plus the server timings),
so a rerun continues where the previous one stopped. Generation stops at the end of the
code block. Extra server arguments go after `--`.

usage: he_server.py SERVER MODEL.gguf humaneval.jsonl OUT.jsonl [--max-new 768] [-- ARGS...]
"""
import argparse, json, os, subprocess, sys, time, urllib.request


def request(port, path, body=None, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def peak_rss_mib(pid):
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("model")
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--port", type=int, default=8792)
    a = ap.parse_args(argv)

    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["id"] for x in open(a.out)}
    todo = [p for p in map(json.loads, open(a.prompts)) if p["id"] not in done]
    if not todo:
        return
    log = open(a.out + ".server.log", "a")
    srv = subprocess.Popen([a.server, "-m", a.model, "-c", "4096", "-t", "4", "-np", "1",
                            "--host", "127.0.0.1", "--port", str(a.port), *extra], stdout=log, stderr=log)
    try:
        for _ in range(1200):
            time.sleep(0.5)
            if srv.poll() is not None:
                raise RuntimeError(f"server exited, see {log.name}")
            try:
                request(a.port, "/health", timeout=2)
                break
            except OSError:
                pass
        for row in todo:
            r = request(a.port, "/completion", {
                "prompt": row["prompt"], "n_predict": a.max_new, "temperature": 0, "top_k": 1,
                "cache_prompt": False, "stop": ["\n```\n", "<|im_end|>", "<turn|>"]})
            tm = r["timings"]
            text = r["content"]
            if r.get("stop_type") == "word":
                text += r.get("stopping_word", "")
            out = dict(row, output=text, n_tokens=tm["predicted_n"],
                       stop="length" if r.get("stop_type") == "limit" else "eos",
                       timings={k: tm.get(k, 0) for k in ("prompt_n", "prompt_ms", "predicted_n",
                                                          "predicted_ms", "draft_n", "draft_n_accepted")},
                       peak_rss_mib=peak_rss_mib(srv.pid))
            with open(a.out, "a") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(row["id"], tm["predicted_n"], "tok,", f"{1000 * tm['predicted_n'] / tm['predicted_ms']:.1f} tok/s",
                  flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
