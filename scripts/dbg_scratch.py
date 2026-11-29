import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from engram import EngramConfig, EngramLM
from ruler_scratch import Tok
from ruler_eval import Builder, task
tok = Tok()
data = np.memmap("data/pg19_val.bin", dtype=np.uint16, mode="r")
ck = torch.load("runs/pg19_full/ckpt.pt", map_location="cuda")
print("cfg", ck["cfg"], "keys", list(ck)[:6])
m = EngramLM(EngramConfig(**ck["cfg"])).cuda(); m.load_state_dict(ck["model"]); m = m.to(torch.bfloat16).eval()
x = torch.from_numpy(data[1000:1000 + 2049].astype(np.int64)).cuda()[None]
with torch.no_grad():
    lo = m(x[:, :-1])[0]
print("val nll", F.cross_entropy(lo[0].float(), x[0, 1:]).item())
g = np.random.default_rng(0); b = Builder(tok, data, g)
for t in range(3):
    seq, a0, spans, pos = task("passkey", b, 512, g)
    xx = torch.tensor(seq).cuda()[None]
    with torch.no_grad():
        lg = m(xx)[0][0]
    end = a0 + spans[-1][1]
    print("gold", seq[a0:end], tok.e.decode(seq[a0:end]), "pred", lg[a0-1:end-1].argmax(-1).tolist(),
          "top5", [tok.e.decode([i]) for i in lg[a0-1].topk(5).indices.tolist()])
    print("ctx tail:", repr(tok.e.decode(seq[a0-30:a0])))
