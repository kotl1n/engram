"""Multi-turn chat: how much of the history does llama-server re-read on every new turn?

A hybrid model cannot roll its recurrent state back to an arbitrary position, so a changed
prompt tail can force a full re-read unless the server kept a checkpoint.

usage: chat_bench.py SERVER MODEL.gguf docs.jsonl [--turns 3] [-- extra server args]
"""
import argparse, json, subprocess, sys, time, urllib.request


def post(port, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        argv, extra = argv[: argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("model")
    ap.add_argument("docs")
    ap.add_argument("--port", type=int, default=8793)
    a = ap.parse_args(argv)
    doc = json.loads(open(a.docs).readline())["text"][:5000]
    questions = ["Summarize the text in two sentences.", "Name one detail from the text.",
                 "Now say it in Russian."]
    for thinking in (False, True):
        log = open(f"chat_{int(thinking)}.log", "w")
        srv = subprocess.Popen([a.server, "-m", a.model, "-c", "8192", "-t", "4", "--port", str(a.port),
                                "--host", "127.0.0.1", "-np", "1", "--jinja", *extra], stdout=log, stderr=log)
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
            messages = [{"role": "system", "content": "Answer briefly. Reference text:\n" + doc}]
            for turn, q in enumerate(questions):
                messages.append({"role": "user", "content": q})
                t0 = time.time()
                r = post(a.port, {"messages": messages, "max_tokens": 60, "temperature": 0, "top_k": 1,
                                  "chat_template_kwargs": {"enable_thinking": thinking}})
                tm = r["timings"]
                msg = r["choices"][0]["message"]
                # what a chat client sends back: the visible answer, without the reasoning
                messages.append({"role": "assistant", "content": msg.get("content") or ""})
                total = r["usage"]["prompt_tokens"]
                print(f"thinking={int(thinking)} turn={turn + 1} history={total} read_now={tm['prompt_n']} "
                      f"prompt_s={tm['prompt_ms'] / 1000:.1f} total_s={time.time() - t0:.1f}", flush=True)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()


if __name__ == "__main__":
    main()
