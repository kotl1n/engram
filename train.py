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
import torch.nn.functional as F

from engram import EngramConfig, EngramLM
from engram.data import recall_batch, TokenFile

PRESETS = {
    "tiny":  dict(d_model=128, n_layer=4, n_head=4, chunk=32, slots=4, d_latent=128, d_sig=32, write_layer=2),
    "recall": dict(d_model=256, n_layer=4, n_head=4, chunk=64, slots=4, d_latent=128, d_sig=32, write_layer=2),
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
    ap.add_argument("--reread_k", type=int, default=0, help="перечитывание: сколько чанков из top_k читать по сырым токенам")
    ap.add_argument("--needles", type=int, default=8)
    ap.add_argument("--far_gap", type=int, default=0,
                    help="recall: мин. расстояние до иголок на оценке (0 -> n_layer*2C, дальше эстафеты по слоям)")
    ap.add_argument("--curriculum_hold", type=float, default=0.15,
                    help="recall: доля шагов в начале, когда иголки лежат рядом с вопросом")
    ap.add_argument("--curriculum", type=float, default=0.5,
                    help="recall: доля шагов, за которую расстояние до иголок растёт от 0 до полного")
    ap.add_argument("--init", help="начать с весов чекпоинта (конфиг берётся из него)")
    ap.add_argument("--mix_retrieval", type=float, default=0.0,
                    help="text: доля строк батча с задачами поиска (ruler_eval: passkey/NIAH/vt на тексте книг)")
    ap.add_argument("--retrieval_weight", type=float, default=1.0, help="вес loss на токенах ответа")
    ap.add_argument("--retrieval_near", type=float, default=0.0,
                    help="доля задач поиска с иголками у самого вопроса (учит само копирование)")
    ap.add_argument("--data"); ap.add_argument("--val")
    ap.add_argument("--vocab", type=int, default=None)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (GPU)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n_layer", type=int, default=0, help="переопределить число слоёв пресета (выравнивание параметров)")
    ap.add_argument("--window_chunks", type=int, default=2, help="точное окно в чанках (>2 требует --attn flex)")
    ap.add_argument("--sel_gate", action="store_true", help="sel: сжатая ветка с гейтом (как NSA)")
    ap.add_argument("--router_distill", type=float, default=0.0, help="вес KL(внимание-учитель || роутер), mem_mode=kv")
    ap.add_argument("--sel_k", type=int, default=0, help="kvsel: добор чанков по оценкам внимания на токен")
    ap.add_argument("--mem_mode", default="latent", choices=["latent", "kv", "sel", "kvsel"], help="kv: точное перечитывание по роутеру; sel: выбор по q·mean(K) в каждом слое + сжатая ветка")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "flex"], help="реализация локального внимания")
    ap.add_argument("--resume", action="store_true", help="продолжить с out/state.pt (модель, оптимизатор, шаг, генератор)")
    ap.add_argument("--save_every", type=int, default=0, help="сохранять state.pt каждые N шагов (0 — только на eval)")
    ap.add_argument("--hf_repo", help="загружать state.pt и log.jsonl в этот репозиторий HF (токен: HF_TOKEN)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = dict(PRESETS[a.preset])
    if a.top_k: kw["top_k"] = a.top_k
    if a.train_top_k: kw["train_top_k"] = a.train_top_k
    if a.reread_k: kw["reread_k"] = a.reread_k
    kw["attn_impl"] = a.attn
    kw["window_chunks"] = a.window_chunks
    kw["mem_mode"] = a.mem_mode
    if a.sel_k: kw["sel_k"] = a.sel_k
    kw["router_distill"] = a.router_distill
    kw["sel_gate"] = a.sel_gate
    if a.n_layer:
        kw["n_layer"] = a.n_layer
    vocab = a.vocab or (256 if a.task == "recall" else 50304)
    cfg = EngramConfig(vocab_size=vocab, mode=a.mode, route_lag=a.route_lag, **kw)
    init = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    if init:
        init_cfg = EngramConfig(**init["cfg"])
        diffs = {k: (getattr(cfg, k), getattr(init_cfg, k)) for k in init_cfg.to_dict()
                 if getattr(cfg, k) != getattr(init_cfg, k)}
        if diffs:
            print(f"WARNING: --init uses checkpoint cfg, overriding CLI/preset values: {diffs}", flush=True)
        cfg = init_cfg
    model = EngramLM(cfg).to(dev)
    if init:
        model.load_state_dict(init["model"])
    print(f"params: {model.num_params()/1e6:.2f}M  cfg={cfg}")
    out_dir = a.out.rstrip("/\\") or "."
    run_name = os.path.basename(os.path.abspath(out_dir))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dict(cfg=cfg.to_dict(), args=vars(a)), f, indent=1)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "ln" in n or n.endswith(".bias") or "log_tau" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.1},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=a.lr, betas=(0.9, 0.95))
    torch._dynamo.config.cache_size_limit = 64  # иначе после смен train/eval flex падает в eager (math) и OOM на 16k
    torch._dynamo.config.accumulated_cache_size_limit = 512
    fwd = torch.compile(model) if a.compile else model
    gen = np.random.default_rng(a.seed)
    train_data = TokenFile(a.data) if a.task == "text" else None
    if a.mix_retrieval > 0:
        assert a.task == "text" and train_data is not None, "--mix_retrieval requires --task text and --data"
        from ruler_eval import Builder, task as ret_task
        from ruler_scratch import Tok
        RET_TASKS = ["passkey", "niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"]
        import ruler_eval
        _tok = Tok()
        ruler_eval.set_simple(_tok.e.encode_ordinary)  # значения из одного токена
        ret_builder = Builder(_tok, train_data.data, gen)
    val_data = TokenFile(a.val) if a.task == "text" and a.val else None
    if a.task == "text" and val_data is None:
        print("WARNING: --val not provided; evaluate() will report train_eval_loss instead of val_loss", flush=True)

    # Локальные окна складываются через слои: эффективная досягаемость local ~ n_layer * 2C.
    far_gap = a.far_gap or cfg.n_layer * 2 * cfg.chunk
    far_gap = min(far_gap, a.seq - 3 * a.needles * 3)  # оставить место под иголки и запросы

    def get_batch(g, train=True, it=None):
        if a.task == "recall":
            if not train:  # оценка: только дальние иголки
                return recall_batch(a.bs, a.seq, a.needles, device=dev, gen=g, min_gap=far_gap)
            h = a.curriculum_hold * a.steps
            frac = 1.0 if a.curriculum <= 0 else min(1.0, max(0.0, it - h) / (a.curriculum * a.steps))
            span = int(3 * a.needles * 2 + frac * a.seq)
            gap = int(g.integers(0, far_gap + 1)) if frac >= 1 else 0
            return recall_batch(a.bs, a.seq, a.needles, device=dev, gen=g, min_gap=gap, span=span)
        d = train_data if (train or val_data is None) else val_data
        x, y = d.batch(a.bs, a.seq, dev, g)
        if train and a.mix_retrieval > 0:
            ans = []
            for r in range(a.bs):
                if g.random() >= a.mix_retrieval:
                    continue
                tname = RET_TASKS[int(g.integers(0, len(RET_TASKS)))]
                near = g.random() < a.retrieval_near
                ret_builder.depth = (0.985, 0.998) if near else (0.05, 0.85)
                seq, a0, spans, _ = ret_task(tname, ret_builder, a.seq + 1, g, split="train")
                t = torch.tensor(seq, device=dev)
                x[r], y[r] = t[:-1], t[1:]
                ans += [(r, p) for p in range(a0 - 1, a0 - 1 + spans[-1][1])]
            return x, y, ans
        return x, y

    @torch.no_grad()
    def evaluate(n=8):
        """val loss, точность на целевых токенах и loss по корзинам позиций (для текста)."""
        model.eval()
        losses, correct, total = [], 0, 0
        edges = [0, 128, 512, 1024, 2048, 4096, 8192, 1 << 30]
        bsum, bcnt = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
        g = np.random.default_rng(999)
        for _ in range(n):
            x, y = get_batch(g, train=False)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=a.amp):
                logits, loss = fwd(x, y)
            losses.append(loss.item())
            m = y != -100
            correct += (logits.argmax(-1)[m] == y[m]).sum().item()
            total += m.sum().item()
            if a.task == "text":
                # по частям: на 16k целиком логиты в float не помещаются
                tl = torch.cat([F.cross_entropy(logits[:, i:i + 2048].float().transpose(1, 2), y[:, i:i + 2048], reduction="none")
                                for i in range(0, logits.shape[1], 2048)], 1).mean(0).cpu().numpy()
                for i in range(len(edges) - 1):
                    seg = tl[edges[i]:edges[i + 1]]
                    bsum[i] += seg.sum(); bcnt[i] += len(seg)
        model.train()
        buckets = {f"{edges[i]}-{min(edges[i+1], a.seq)}": round(float(bsum[i] / bcnt[i]), 4)
                   for i in range(len(edges) - 1) if bcnt[i] > 0}
        return float(np.mean(losses)), correct / max(total, 1), buckets

    state_path = os.path.join(out_dir, "state.pt")
    start = 1
    if a.resume and a.hf_repo and not os.path.exists(state_path):
        from engram import hf_ckpt
        got = hf_ckpt.load(a.hf_repo, run_name, out_dir, ("state.pt", "log.jsonl"))
        if got is None:     # старая схема: всё в одном репозитории
            from huggingface_hub import hf_hub_download
            try:
                for f in ("state.pt", "log.jsonl"):
                    hf_hub_download(a.hf_repo, f"{run_name}/{f}", local_dir=os.path.dirname(os.path.abspath(out_dir)))
            except Exception as e:
                print("resume: в HF нет состояния:", e, flush=True)
    if a.resume and os.path.exists(state_path):
        sd = torch.load(state_path, map_location=dev, weights_only=False)
        if sd.get("cfg") != cfg.to_dict():
            raise ValueError(f"Resume config mismatch: checkpoint={sd.get('cfg')} vs current={cfg.to_dict()}")
        model.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"])
        gen.bit_generator.state = sd["gen"]; torch.set_rng_state(sd["torch_rng"].cpu())
        if sd.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in sd["cuda_rng"]])
        start = sd["it"] + 1
        print(f"resume: шаг {start}", flush=True)

    def save_state(it):
        tmp = state_path + ".tmp"
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), it=it, gen=gen.bit_generator.state,
                        torch_rng=torch.get_rng_state(), cuda_rng=cuda_rng, cfg=cfg.to_dict()), tmp)
        os.replace(tmp, state_path)
        if a.hf_repo:
            try:
                from engram import hf_ckpt
                hf_ckpt.save(a.hf_repo, run_name, out_dir, ("state.pt", "log.jsonl", "config.json"), it)
            except Exception as e:      # сеть/HF не должны останавливать обучение
                print("hf upload failed:", e, flush=True)

    if a.hf_repo:     # проверить загрузку сразу: молча упавшая загрузка = потерянный прогон при обрыве сессии
        from engram import hf_ckpt
        hf_ckpt.check(a.hf_repo, run_name)
        print("hf upload ok", flush=True)
    t0 = time.time()
    warmup = max(1, a.warmup)
    with open(os.path.join(out_dir, "log.jsonl"), "a") as log:
        for it in range(start, a.steps + 1):
            lr = a.lr * min(1.0, it / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, it / a.steps))))
            for gp in opt.param_groups:
                gp["lr"] = lr
            loss_acc = 0.0
            for _ in range(a.accum):
                bt = get_batch(gen, it=it)
                x, y = bt[0], bt[1]
                ans = bt[2] if len(bt) > 2 else []
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=a.amp):
                    logits, loss = fwd(x, y)
                if ans:  # отдельный loss на токенах ответа: иначе их ~10 на 4096 токенов строки
                    bi = torch.tensor([r for r, _ in ans], device=dev)
                    pi = torch.tensor([p for _, p in ans], device=dev)
                    n_ret_rows = max(1, len({r for r, _ in ans}))
                    loss = loss + a.retrieval_weight * (n_ret_rows / a.bs) * F.cross_entropy(logits[bi, pi].float(), y[bi, pi])
                loss_acc += loss.item() / a.accum
                (loss / a.accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            if it % 50 == 0:
                print(f"it {it} loss {loss_acc:.4f} lr {lr:.2e} {(time.time()-t0)/(it-start+1):.3f}s/it", flush=True)
            if it % a.eval_every == 0 or it == a.steps:
                vl, acc, buckets = evaluate()
                loss_key = "train_eval_loss" if (a.task == "text" and val_data is None) else "val_loss"
                rec = {"it": it, loss_key: vl, "acc": acc, "time": time.time() - t0}
                if buckets:
                    rec["loss_by_pos"] = buckets
                print("EVAL", rec, flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                ckpt_tmp = os.path.join(out_dir, "ckpt.pt.tmp")
                torch.save(dict(model=model.state_dict(), cfg=cfg.to_dict()), ckpt_tmp)
                os.replace(ckpt_tmp, os.path.join(out_dir, "ckpt.pt"))
                if not a.save_every:
                    save_state(it)
            if a.save_every and it % a.save_every == 0:     # после eval: в log.jsonl на HF попадает и оценка этого шага
                save_state(it)


if __name__ == "__main__":
    main()
