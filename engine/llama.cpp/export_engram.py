"""
Экспорт адаптера Engram (writer, роутер, адаптеры слоёв) в engram.bin для llama-engram.

  python export_engram.py --model models/lin --adapter runs/lin_engram --out engram.bin
  python export_engram.py --model models/lin --zero-shot --out engram_zs.bin   # без обучения
"""
import argparse
import json
import math
import os
import struct
import sys
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from engram.qwen import QwenEngramConfig, QwenEngram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--adapter")
    grp.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top_k", type=int)
    ap.add_argument("--route_every", type=int)
    a = ap.parse_args()

    with open(os.path.join(a.model, "config.json"), "r", encoding="utf-8") as f:
        hf = json.load(f)

    if a.adapter:
        ck_path = os.path.join(a.adapter, "engram_adapter.pt")
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        cfg = dict(ck["cfg"])
        sd = ck["state"]
        if cfg.get("hidden_size") != hf["hidden_size"]:
            raise ValueError(
                f"hidden_size mismatch: adapter={cfg.get('hidden_size')} vs model={hf['hidden_size']}"
            )
        if cfg.get("num_hidden_layers") != hf["num_hidden_layers"]:
            raise ValueError(
                f"num_hidden_layers mismatch: adapter={cfg.get('num_hidden_layers')} vs model={hf['num_hidden_layers']}"
            )
        if "rms_norm_eps" in cfg and "rms_norm_eps" in hf:
            if not math.isclose(cfg["rms_norm_eps"], hf["rms_norm_eps"], rel_tol=1e-5, abs_tol=1e-9):
                raise ValueError(
                    f"rms_norm_eps mismatch: adapter={cfg['rms_norm_eps']} vs model={hf['rms_norm_eps']}"
                )
    else:
        c = QwenEngramConfig.from_hf(hf, reread_k=0)
        torch.manual_seed(0)
        m = QwenEngram(c)
        sd = {k: v for k, v in m.state_dict().items() if k.startswith(("writer", "router", "adapters"))}
        cfg = asdict(c)

    if a.top_k is not None:
        cfg["top_k"] = a.top_k
    if a.route_every is not None:
        cfg["route_every"] = a.route_every

    keys = (
        "chunk", "sinks", "slots", "write_layer", "top_k", "route_every", "d_sig",
        "hidden_size", "num_hidden_layers", "rms_norm_eps", "mem_offset", "mem_bias",
        "window_chunks", "reread_k",
    )
    hdr = {k: cfg[k] for k in keys if k in cfg}
    hdr.setdefault("route_every", 0)
    hdr.setdefault("rms_norm_eps", hf.get("rms_norm_eps", 1e-6))
    hdr.setdefault("mem_offset", 0)
    hdr.setdefault("mem_bias", "logp")
    hdr.setdefault("window_chunks", 2)
    hdr.setdefault("reread_k", 0)

    if hdr["reread_k"] != 0:
        print(
            f"warning: reread_k={hdr['reread_k']} is not supported by llama-engram (Stage 2 requires reread_k=0)",
            file=sys.stderr,
        )

    js = json.dumps(hdr).encode("utf-8")
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    with open(a.out, "wb") as f:
        f.write(b"ENGRAM01")
        f.write(struct.pack("<I", len(js)))
        f.write(js)
        for k in (
            "writer.norm.weight", "writer.q", "writer.seg_bias",
            "router.norm.weight", "router.q.weight", "router.s.weight",
        ):
            f.write(f32(sd[k]))
        f.write(f32(sd["router.log_tau"].reshape(1)))
        for l in range(cfg["write_layer"], cfg["num_hidden_layers"]):
            f.write(f32(sd[f"adapters.{l}.weight"]))
    print(a.out, hdr, os.path.getsize(a.out) / 2**20, "MB")


if __name__ == "__main__":
    main()
