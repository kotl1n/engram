"""Рисует docs/long_context.svg (ru) и docs/long_context_en.svg (en): длинный контекст и поиск для
Lin-1.1-Epsilon → Engram (числа из RESULTS.md, разделы 7i и 8).  python docs/make_longctx_svg.py [ru|en]"""
import math, os, sys

LANG = sys.argv[1] if len(sys.argv) > 1 else "ru"
TR = {
    "Engram: длинный контекст до 2M токенов на одной L4": "Engram: up to 2M-token context on a single L4",
    "Lin-1.1-Epsilon (Qwen2.5-0.5B, обучена на 32k) переведена в Engram без переобучения базы: учились ~3% параметров (writer, роутер, адаптеры). NVIDIA L4 (22 ГиБ).":
        "Lin-1.1-Epsilon (Qwen2.5-0.5B, trained on 32k) converted to Engram with frozen base weights: only ~3% of parameters trained (writer, router, adapters). NVIDIA L4 (22 GiB).",
    "Память под контекст: до 90 раз меньше KV-кэша": "Context memory: up to 90× smaller than the KV cache",
    "Без весов модели (~0.92 ГиБ у обоих); ось Y логарифмическая": "Excluding model weights (~0.92 GiB for both); log Y axis",
    "10 МиБ": "10 MiB", "100 МиБ": "100 MiB", "1 ГиБ": "1 GiB", "10 ГиБ": "10 GiB",
    "22.9 ГиБ": "22.9 GiB", "260 МиБ": "260 MiB", "38 МиБ": "38 MiB",
    "Трансформер: KV-кэш": "Transformer: KV cache", "Engram: вся память под контекст": "Engram: all context memory",
    "Engram: постоянная часть (окно, кэш чанков)": "Engram: constant part (window, chunk cache)",
    "Качество текста не падает за пределами 32k": "Text quality holds far beyond 32k",
    "NLL по участкам книги (меньше — лучше); каждая линия — один длинный текст": "NLL by position segment (lower is better); each line is one long text",
    "← длина обучения модели (32k)": "← model's training length (32k)",
    "Engram, текст 1M токенов": "Engram, 1M-token text", "Engram, текст 2M токенов": "Engram, 2M-token text",
    "Поиск факта в длинном тексте": "Finding a fact in a long text",
    "Найдено иголок из 10 (9 похожих отвлекающих на каждый вопрос)": "Needles found out of 10 (9 similar distractors per question)",
    "не влезает": "OOM",
    "Engram, нужный чанк подсказан": "Engram, oracle chunk", "Трансформер": "Transformer",
    "Engram, обученный роутер": "Engram, learned router",
    "Роутер обучался на текстах до 4k (≤32 кандидата): среди тысяч кандидатов он пока не находит нужный чанк.":
        "The router was trained on ≤4k texts (≤32 candidates); among thousands of candidates it does not yet find the right chunk.",
    "Короткий контекст: поиск наравне с трансформером": "Short context: retrieval on par with the transformer",
    "RULER-подобные задачи, 4k токенов, генерация; доля верных ответов": "RULER-style tasks, 4k tokens, generation; accuracy",
    "Один ключ": "Single key", "4 ключа, 3 отвлекающих": "4 keys, 3 distractors", "4 значения одного ключа": "4 values of one key",
    "2 ключа сразу": "2 keys at once", "Цепочка переменных": "Variable tracking",
    "Engram, роутер": "Engram, router", "Engram, нужные чанки": "Engram, oracle chunks",
    "Числа: RESULTS.md, разделы 7i и 8. «Найдено из 10» — 10 иголок в одном тексте; при n=10–15 разница в 1–2 ответа — в пределах шума.":
        "Numbers: RESULTS.md, sections 7i and 8. 'Found out of 10' = 10 needles in one text; with n=10–15, differences of 1–2 answers are within noise.",
}

W, H = 1240, 1100
FONT = "Inter, 'Helvetica Neue', Arial, sans-serif"
INK, INK2, GRID, AXIS, BG = "#191919", "#5f6368", "#e6e6e6", "#b8b8b8", "#ffffff"
COL = {"engram": "#257de0", "full": "#f47230", "oracle": "#6a4ce2", "alt": "#00a888", "limit": "#9aa0a6"}
out = []


def t(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    if LANG == "en":
        s = TR.get(s, s)
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def line(x1, y1, x2, y2, c=GRID, w=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{d}/>')


def dot(x, y, c, r=5, hollow=False):
    fill = BG if hollow else c
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{c if hollow else BG}" stroke-width="2"/>')


def poly(pts, c, w=2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{c}" '
               f'stroke-width="{w}" stroke-linejoin="round"{d}/>')


def panel_title(x, y, title, sub):
    t(x, y, title, 16, INK, weight=600)
    t(x, y + 20, sub, 12.5, INK2)


def legend(x, y, items):
    for name, c, kind in items:
        if kind == "line":
            line(x, y - 4, x + 16, y - 4, c, 2.5)
        elif kind == "dash":
            line(x, y - 4, x + 16, y - 4, c, 2, "4 3")
        else:
            dot(x + 8, y - 4, c, 5)
        t(x + 22, y, name, 12.5, INK)
        x += 34 + len(TR.get(name, name) if LANG == "en" else name) * 6.9


# ------------------------------------------------------------------ header
t(40, 50, "Engram: длинный контекст до 2M токенов на одной L4", 26, INK, weight=650)
t(40, 76, "Lin-1.1-Epsilon (Qwen2.5-0.5B, обучена на 32k) переведена в Engram без переобучения базы: учились ~3% параметров (writer, роутер, адаптеры). NVIDIA L4 (22 ГиБ).", 14, INK2)

PW, PH = 560, 420
pan = [(40, 110), (640, 110), (40, 590), (640, 590)]
CTX = [32768, 131072, 524288, 1048576, 2000000]
CTXL = ["32k", "128k", "512k", "1M", "2M"]


def logx(L, R):
    a, b = math.log2(CTX[0]), math.log2(CTX[-1])
    return lambda n: L + (math.log2(n) - a) / (b - a) * (R - L)


# ------------------------------------------------------------------ A: memory for context
x0, y0 = pan[0]
panel_title(x0, y0 + 20, "Память под контекст: до 90 раз меньше KV-кэша",
            "Без весов модели (~0.92 ГиБ у обоих); ось Y логарифмическая")
L, R, T, B = x0 + 70, x0 + PW - 30, y0 + 80, y0 + PH - 70
sx = logx(L, R)
ylo, yhi = math.log10(10), math.log10(65536)            # МиБ
sy = lambda mib: B - (math.log10(mib) - ylo) / (yhi - ylo) * (B - T)
for mib, lab in [(10, "10 МиБ"), (100, "100 МиБ"), (1024, "1 ГиБ"), (10240, "10 ГиБ")]:
    line(L, sy(mib), R, sy(mib)); t(L - 10, sy(mib) + 4, lab, 12, INK2, "end")
for n, s_ in zip(CTX, CTXL):
    t(sx(n), B + 20, s_, 12, INK2, "middle")
kv = [384, 1536, 6144, 12288, 23437.5]                    # МиБ, KV fp16 трансформера
tot = [38.3, 49.4, 93.6, 152.6, 259.7]                   # МиБ, всё состояние Engram в VRAM (вкл. хранилище)
const = [34.7, 34.9, 35.6, 36.6, 38.4]                   # МиБ, окно + sinks + кэш перечитанных чанков
mini = [n * 6 / 2**20 + 36 for n in CTX]                 # МиБ, если не хранить неиспользуемые энграммы (~6 Б/токен)
poly([(sx(n), sy(v)) for n, v in zip(CTX, kv)], COL["full"])
for n, v in zip(CTX, kv):
    dot(sx(n), sy(v), COL["full"], 4.5)
poly([(sx(n), sy(v)) for n, v in zip(CTX, tot)], COL["engram"])
for n, v in zip(CTX, tot):
    dot(sx(n), sy(v), COL["engram"], 4.5)
poly([(sx(n), sy(v)) for n, v in zip(CTX, const)], COL["alt"], 2, "5 4")
for n, v in zip(CTX, const):
    dot(sx(n), sy(v), COL["alt"], 3.5)
t(sx(CTX[-1]) - 4, sy(23437.5) + 22, "22.9 ГиБ", 12.5, INK, "end", 600)
t(sx(CTX[-1]) - 8, sy(259.7) - 10, "260 МиБ", 12.5, INK, "end", 600)
t(sx(CTX[-1]) - 8, sy(38.4) + 18, "38 МиБ", 12.5, INK, "end", 600)
legend(L - 30, B + 42, [("Трансформер: KV-кэш", COL["full"], "line"),
                        ("Engram: вся память под контекст", COL["engram"], "line")])
legend(L - 30, B + 62, [("Engram: постоянная часть (окно, кэш чанков)", COL["alt"], "dash")])

# ------------------------------------------------------------------ B: NLL by position
x0, y0 = pan[1]
panel_title(x0, y0 + 20, "Качество текста не падает за пределами 32k",
            "NLL по участкам книги (меньше — лучше); каждая линия — один длинный текст")
L, R, T, B = x0 + 50, x0 + PW - 30, y0 + 80, y0 + PH - 60
cats = ["0–4k", "4–32k", "32–128k", "128–512k", "512k–1M", "1M–2M"]
sxc = lambda i: L + (i + 0.5) / len(cats) * (R - L)
lo, hi = 3.3, 4.5
sy = lambda v: B - (v - lo) / (hi - lo) * (B - T)
for v in [3.4, 3.6, 3.8, 4.0, 4.2, 4.4]:
    line(L, sy(v), R, sy(v)); t(L - 10, sy(v) + 4, f"{v:.1f}", 12, INK2, "end")
for i, cname in enumerate(cats):
    t(sxc(i), B + 20, cname, 11.5, INK2, "middle")
xb = (sxc(1) + sxc(2)) / 2
line(xb, T - 10, xb, B, COL["limit"], 1.5, "6 4")
t(xb + 6, T - 2, "← длина обучения модели (32k)", 11.5, INK2)
r1m = [3.44, 3.43, 3.92, 3.72, 3.79]
r2m = [3.79, 4.07, 3.78, 4.23, 4.31, 3.72]
poly([(sxc(i), sy(v)) for i, v in enumerate(r1m)], COL["engram"])
for i, v in enumerate(r1m):
    dot(sxc(i), sy(v), COL["engram"], 4.5)
poly([(sxc(i), sy(v)) for i, v in enumerate(r2m)], COL["alt"])
for i, v in enumerate(r2m):
    dot(sxc(i), sy(v), COL["alt"], 4.5)
t(sxc(5) + 8, sy(3.72) + 4, "3.72", 12.5, INK, weight=600)
legend(L, B + 46, [("Engram, текст 1M токенов", COL["engram"], "line"), ("Engram, текст 2M токенов", COL["alt"], "line")])

# ------------------------------------------------------------------ C: long-context retrieval
x0, y0 = pan[2]
panel_title(x0, y0 + 20, "Поиск факта в длинном тексте",
            "Найдено иголок из 10 (9 похожих отвлекающих на каждый вопрос)")
L, R, T, B = x0 + 50, x0 + PW - 30, y0 + 80, y0 + PH - 60
sx = logx(L, R)
sy = lambda v: B - v / 10 * (B - T)
for v in range(0, 11, 2):
    line(L, sy(v), R, sy(v)); t(L - 10, sy(v) + 4, f"{v}", 12, INK2, "end")
for n, s in zip(CTX, CTXL):
    t(sx(n), B + 20, s, 12, INK2, "middle")
orc = [(131072, 5), (524288, 8), (1048576, 8), (2000000, 8)]
full = [(32768, 3), (131072, 1)]
rout = [(32768, 3), (131072, 0), (524288, 0), (1048576, 0), (2000000, 0)]
poly([(sx(n), sy(v)) for n, v in orc], COL["oracle"])
for n, v in orc:
    dot(sx(n), sy(v), COL["oracle"], 5)
poly([(sx(n), sy(v)) for n, v in full], COL["full"])
for n, v in full:
    dot(sx(n), sy(v), COL["full"], 5)
for n in CTX[2:]:
    t(sx(n), sy(1.6), "не влезает", 11, COL["full"], "middle", 600)
poly([(sx(n), sy(v)) for n, v in rout], COL["engram"], 2, "5 4")
for n, v in rout:
    dot(sx(n), sy(v), COL["engram"], 4.5, hollow=True)
legend(L, B + 42, [("Engram, нужный чанк подсказан", COL["oracle"], "line"),
                   ("Трансформер", COL["full"], "line")])
legend(L, B + 62, [("Engram, обученный роутер", COL["engram"], "dash")])
t(L, B + 84, "Роутер обучался на текстах до 4k (≤32 кандидата): среди тысяч кандидатов он пока не находит нужный чанк.", 11.5, INK2)

# ------------------------------------------------------------------ D: short-context RULER
x0, y0 = pan[3]
panel_title(x0, y0 + 20, "Короткий контекст: поиск наравне с трансформером",
            "RULER-подобные задачи, 4k токенов, генерация; доля верных ответов")
L, R, T, B = x0 + 200, x0 + PW - 30, y0 + 80, y0 + PH - 60
tasks = [("Один ключ", 0.80, 0.80, 0.80), ("4 ключа, 3 отвлекающих", 0.87, 0.60, 0.87),
         ("4 значения одного ключа", 0.55, 0.55, 0.67), ("2 ключа сразу", 0.40, 0.33, 0.37),
         ("Цепочка переменных", 0.13, 0.11, 0.24)]
sxv = lambda v: L + v * (R - L)
for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    line(sxv(v), T - 6, sxv(v), B); t(sxv(v), B + 20, f"{v:.1f}", 12, INK2, "middle")
step = (B - T) / len(tasks)
for i, (name, f, r, o) in enumerate(tasks):
    y = T + step * (i + 0.5)
    t(L - 14, y + 4.5, name, 12.5, INK, "end")
    line(sxv(min(f, r, o)), y, sxv(max(f, r, o)), y, "#d9d9d9", 2)
    dot(sxv(f), y - 7, COL["full"], 6)
    dot(sxv(r), y, COL["engram"], 6)
    dot(sxv(o), y + 7, COL["oracle"], 6)
legend(x0 + 20, B + 46, [("Трансформер", COL["full"], "dot"), ("Engram, роутер", COL["engram"], "dot"),
                         ("Engram, нужные чанки", COL["oracle"], "dot")])

t(40, H - 18, "Числа: RESULTS.md, разделы 7i и 8. «Найдено из 10» — 10 иголок в одном тексте; при n=10–15 разница в 1–2 ответа — в пределах шума.",
  11.5, INK2)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">'
       f'<rect width="{W}" height="{H}" fill="{BG}"/>' + "".join(out) + "</svg>")
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_context.svg" if LANG == "ru" else "long_context_en.svg")
open(p, "w").write(svg)
print(p)
