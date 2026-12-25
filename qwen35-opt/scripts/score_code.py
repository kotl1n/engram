"""Score greedy HumanEval generations (qeval gen output) by running the unit tests.

The generated code is untrusted: each program runs in its own process with no network
(`unshare -rn`), an empty temporary directory, a memory limit and a timeout.

usage: score_code.py BASE.jsonl [OTHER.jsonl...]
"""
import json, os, re, resource, subprocess, sys, tempfile


def extract(row):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", row["output"], re.S)
    code = max(blocks, key=len) if blocks else row["output"]
    if f"def {row['entry']}" not in code:  # only the body was written
        code = row["code_prefix"] + code
    return code


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def passes(row):
    program = extract(row) + "\n" + row["test"] + f"\ncheck({row['entry']})\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        open(path, "w").write(program)
        try:
            r = subprocess.run(["unshare", "-rn", sys.executable, "-I", path], cwd=d, timeout=15,
                               capture_output=True, preexec_fn=limits, env={"PATH": "/usr/bin:/bin"})
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def main():
    for p in sys.argv[1:]:
        rows = [json.loads(x) for x in open(p)]
        ok = [passes(r) for r in rows]
        cut = sum(r.get("stop") == "length" for r in rows)
        print(f"{os.path.basename(p)[:-6]:40s} pass@1={sum(ok) / len(ok):.3f} n={len(ok)} truncated={cut} "
              f"failed={[r['id'].split('/')[-1] for r, o in zip(rows, ok) if not o]}")


if __name__ == "__main__":
    main()
