"""
Экспорт адаптера Engram (writer, роутер, адаптеры слоёв) в engram.bin для llama-engram.

  python export_engram.py --model models/lin --adapter runs/lin_engram --out engram.bin
  python export_engram.py --model models/lin --zero-shot --out engram_zs.bin   # без обучения
"""
import argparse, json, os, struct, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from engram.qwen import QwenEngramConfig, QwenEngram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top_k", type=int); ap.add_argument("--route_every", type=int)
    a = ap.parse_args()
    hf = json.load(open(os.path.join(a.model, "config.json")))
    if a.adapter:
        ck = torch.load(os.path.join(a.adapter, "engram_adapter.pt"), map_location="cpu")
        cfg = ck["cfg"]; sd = ck["state"]
    else:
        c = QwenEngramConfig.from_hf(hf)
        torch.manual_seed(0)
        m = QwenEngram(c)
        sd = {k: v for k, v in m.state_dict().items() if k.startswith(("writer", "router", "adapters"))}
        from dataclasses import asdict
        cfg = asdict(c)
    if a.top_k: cfg["top_k"] = a.top_k
    if a.route_every is not None: cfg["route_every"] = a.route_every
    hdr = {k: cfg[k] for k in ("chunk", "sinks", "slots", "write_layer", "top_k", "route_every", "d_sig",
                               "hidden_size", "num_hidden_layers") if k in cfg}
    hdr.setdefault("route_every", 0)
    js = json.dumps(hdr).encode()
    f32 = lambda t: t.detach().float().cpu().numpy().astype(np.float32).tobytes()
    with open(a.out, "wb") as f:
        f.write(b"ENGRAM01"); f.write(struct.pack("<I", len(js))); f.write(js)
        for k in ("writer.norm.weight", "writer.q", "writer.seg_bias", "router.norm.weight",
                  "router.q.weight", "router.s.weight"):
            f.write(f32(sd[k]))
        f.write(f32(sd["router.log_tau"].reshape(1)))
        for l in range(cfg["write_layer"], cfg["num_hidden_layers"]):
            f.write(f32(sd[f"adapters.{l}.weight"]))
    print(a.out, hdr, os.path.getsize(a.out) / 2**20, "MB")


if __name__ == "__main__":
    main()
