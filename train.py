"""
Обучение Engram LM.

Примеры:
  # синтетика (проверка, что память реально работает), CPU/GPU
  python train.py --task recall --mode engram --preset tiny --seq 1024 --steps 3000
  python train.py --task recall --mode local  --preset tiny --seq 1024 --steps 3000

  # текст на RTX 4070
  python prepare_data.py --dataset pg19 --max_tokens 300_000_000
  python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin \
      --mode engram --preset small --seq 4096 --bs 8 --steps 20000 --amp --compile
"""
import argparse, json, math, os, time
import numpy as np
import torch

from engram import EngramConfig, EngramLM
from engram.data import recall_batch, TokenFile

PRESETS = {
    "tiny":  dict(d_model=128, n_layer=4, n_head=4, chunk=32, slots=4, d_latent=128, d_sig=32, write_layer=2),
    "small": dict(d_model=512, n_layer=8, n_head=8, chunk=64, slots=4, d_latent=256, d_sig=64, write_layer=3),
    "base":  dict(d_model=768, n_layer=12, n_head=12, chunk=64, slots=4, d_latent=384, d_sig=64, write_layer=4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="recall", choices=["recall", "text"])
    ap.add_argument("--mode", default="engram", choices=["engram", "local", "full"])
    ap.add_argument("--preset", default="tiny", choices=list(PRESETS))
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--train_top_k", type=int, default=None)
    ap.add_argument("--route_lag", type=int, default=1)
    ap.add_argument("--needles", type=int, default=8)
    ap.add_argument("--data"); ap.add_argument("--val")
    ap.add_argument("--vocab", type=int, default=None)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (GPU)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = dict(PRESETS[a.preset])
    if a.top_k: kw["top_k"] = a.top_k
    if a.train_top_k: kw["train_top_k"] = a.train_top_k
    vocab = a.vocab or (256 if a.task == "recall" else 50304)
    cfg = EngramConfig(vocab_size=vocab, mode=a.mode, route_lag=a.route_lag, **kw)
    model = EngramLM(cfg).to(dev)
    print(f"params: {model.num_params()/1e6:.2f}M  cfg={cfg}")
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(cfg=cfg.to_dict(), args=vars(a)), open(os.path.join(a.out, "config.json"), "w"), indent=1)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    fwd = torch.compile(model) if a.compile else model
    gen = np.random.default_rng(a.seed)
    egen = np.random.default_rng(12345)
    train_data = TokenFile(a.data) if a.task == "text" else None
    val_data = TokenFile(a.val) if a.task == "text" and a.val else None

    def get_batch(g, train=True):
        if a.task == "recall":
            return recall_batch(a.bs, a.seq, a.needles, device=dev, gen=g)
        d = train_data if (train or val_data is None) else val_data
        return d.batch(a.bs, a.seq, dev, g)

    @torch.no_grad()
    def evaluate(n=8):
        model.eval()
        losses, correct, total = [], 0, 0
        g = np.random.default_rng(999)
        for _ in range(n):
            x, y = get_batch(g, train=False)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=a.amp):
                logits, loss = model(x, y)
            losses.append(loss.item())
            m = y != -100
            correct += (logits.argmax(-1)[m] == y[m]).sum().item()
            total += m.sum().item()
        model.train()
        return float(np.mean(losses)), correct / max(total, 1)

    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time()
    for it in range(1, a.steps + 1):
        lr = a.lr * min(1, it / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, it / a.steps))))
        for gp in opt.param_groups:
            gp["lr"] = lr
        for _ in range(a.accum):
            x, y = get_batch(gen)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=a.amp):
                _, loss = fwd(x, y)
            (loss / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if it % 50 == 0:
            print(f"it {it} loss {loss.item():.4f} lr {lr:.2e} {(time.time()-t0)/it:.3f}s/it", flush=True)
        if it % a.eval_every == 0 or it == a.steps:
            vl, acc = evaluate()
            rec = dict(it=it, val_loss=vl, acc=acc, time=time.time() - t0)
            print("EVAL", rec, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save(dict(model=model.state_dict(), cfg=cfg.to_dict()), os.path.join(a.out, "ckpt.pt"))


if __name__ == "__main__":
    main()
