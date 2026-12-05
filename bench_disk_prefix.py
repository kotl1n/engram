"""CPU single-layer B=1 decode. Both file policies use identical logits and backing file."""
from contextlib import ExitStack
import argparse
import json
import os
import statistics
import tempfile
import time

import torch
from engram.disk_decode import DiskPrefix


def physical_read_bytes():
    # Linux I/O charged to this process, including filesystem readahead.
    try:
        with open("/proc/self/io") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("read_bytes:"))
    except (OSError, StopIteration):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctx", type=int, default=262144)
    parser.add_argument("--directory", default=None)
    parser.add_argument("--disk-keys", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(2)
    groups, heads, dim, chunk = 2, 4, 32, 32
    q = torch.randn(1, heads, 1, dim)
    k = torch.randn(1, groups, args.ctx, dim)
    v = torch.randn_like(k)
    sk, sv = torch.randn_like(k[:, :, :1]), torch.randn_like(v[:, :, :1])
    scale = dim ** -0.5
    for kind in ("diffuse", "four_needles"):
        if kind == "four_needles":
            for h in range(heads):
                # One high-logit token for each head, in distant distinct chunks.
                token = (h + 1) * args.ctx // (heads + 1)
                k[0, h // 2, token] = q[0, h, 0] * (32 / (scale * q[0, h, 0].square().sum()))
        with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
            keys = torch.cat((k, sk), 2).repeat_interleave(heads // groups, 1)
            values = torch.cat((v, sv), 2).repeat_interleave(heads // groups, 1)
            samples = []
            for _ in range(args.repeats + 1):
                t = time.perf_counter()
                ref = torch.nn.functional.scaled_dot_product_attention(q, keys, values).transpose(1, 2)
                samples.append(1000 * (time.perf_counter() - t))
            print(json.dumps(dict(kind=kind, ctx=args.ctx, policy="resident_sdpa",
                                  median_ms=statistics.median(samples[1:]))), flush=True)
            del keys, values
            store = DiskPrefix(k, v, os.path.join(tmp, "v"), chunk, disk_keys=args.disk_keys, index=args.disk_keys)
            with ExitStack() as stack:
                f = stack.enter_context(open(store.path, "rb"))
                os.fsync(f.fileno())
                key_file = stack.enter_context(open(store.key_path, "rb")) if args.disk_keys else None
                if key_file:
                    os.fsync(key_file.fileno())
                for eps in (0, .01):
                    samples, physical_reads = [], []
                    for _ in range(args.repeats + 1):
                        if args.cold:
                            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                            if key_file:
                                os.posix_fadvise(key_file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        store.key_bytes_read = store.bytes_read = 0
                        before = physical_read_bytes()
                        t = time.perf_counter()
                        y = store.attend(q, sk, sv, scale, eps)
                        samples.append(1000 * (time.perf_counter() - t))
                        after = physical_read_bytes()
                        if before is not None and after is not None:
                            physical_reads.append(after - before)
                    print(json.dumps(dict(kind=kind, ctx=args.ctx, cold_hint=args.cold, epsilon=eps,
                                          median_ms=statistics.median(samples[1:]), value_bytes=store.bytes_read,
                                          key_bytes_from_file=store.key_bytes_read,
                                          os_read_bytes=statistics.median(physical_reads[1:]) if physical_reads else None,
                                          max_abs=(ref-y).abs().max().item())), flush=True)


if __name__ == "__main__":
    main()
