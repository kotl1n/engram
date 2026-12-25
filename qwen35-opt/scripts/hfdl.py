"""Parallel ranged download of files from a Hugging Face repo with sha256 check.
usage: hfdl.py REPO OUTDIR FILE [FILE...]"""
import concurrent.futures as cf, hashlib, json, os, subprocess, sys, time, urllib.request

repo, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true", timeout=60) as r:
    tree = {f["path"]: f for f in json.load(r)}
CHUNK = 64 << 20

def part(url, dst, s, e):
    for attempt in range(6):
        p = subprocess.run(["curl", "-sSL", "--fail", "--max-time", "600", "-r", f"{s}-{e}", url],
                           capture_output=True)
        if p.returncode == 0 and len(p.stdout) == e - s + 1:
            fd = os.open(dst, os.O_WRONLY)
            os.pwrite(fd, p.stdout, s); os.close(fd)
            return
        time.sleep(2 ** attempt)
    raise RuntimeError(f"range {s}-{e} failed: {p.stderr[:300]}")

for name in names:
    meta = tree[name]; size = meta["size"]; dst = os.path.join(out, os.path.basename(name))
    if os.path.exists(dst) and os.path.getsize(dst) == size and not os.path.exists(dst + ".part"):
        print("have", dst); continue
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    open(dst + ".part", "w").close()
    with open(dst, "wb") as f: f.truncate(size)
    t = time.time()
    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda s: part(url, dst, s, min(s + CHUNK, size) - 1), range(0, size, CHUNK)))
    want = meta.get("lfs", {}).get("oid")
    if want:
        h = hashlib.sha256()
        with open(dst, "rb") as f:
            while b := f.read(8 << 20): h.update(b)
        if h.hexdigest() != want: raise RuntimeError(f"sha256 mismatch for {dst}")
    os.remove(dst + ".part")
    print(f"done {dst} {size/1e9:.2f} GB in {time.time()-t:.0f}s sha256-ok={bool(want)}", flush=True)
