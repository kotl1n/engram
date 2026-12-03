"""Рисует docs/benchmarks.svg из результатов в RESULTS.md (числа вписаны здесь же)."""
import math, os

W, H = 1240, 1010
FONT = "Inter, 'Helvetica Neue', Arial, sans-serif"
INK, INK2, GRID, AXIS, BG = "#191919", "#5f6368", "#e6e6e6", "#b8b8b8", "#ffffff"
COL = {"engram": "#257de0", "full": "#f47230", "local": "#00a888", "reread": "#6a4ce2"}
NAME = {"engram": "Engram", "full": "Обычный трансформер", "local": "Только локальное окно", "reread": "Engram + перечитывание"}
out = []
def t(x, y, s, size=13, fill=INK, anchor="start", weight=400, extra=""):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>')
def line(x1, y1, x2, y2, c=GRID, w=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{d}/>')
def dot(x, y, c, r=5):
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="{BG}" stroke-width="2"/>')
def poly(pts, c, w=2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round"{d}/>')
def panel_title(x, y, title, sub):
    t(x, y, title, 16, INK, weight=600); t(x, y + 20, sub, 12.5, INK2)
def legend(x, y, keys):
    for k in keys:
        out.append(f'<rect x="{x}" y="{y-9}" width="10" height="10" rx="2" fill="{COL[k]}"/>')
        t(x + 15, y, NAME[k], 12.5, INK)
        x += 40 + len(NAME[k]) * 7.2

# ---------------------------------------------------------------- header
t(40, 50, "Engram: результаты бенчмарков", 26, INK, weight=650)
t(40, 76, "Модели ~65M параметров, одинаковое обучение на книгах PG19 (окна 4096 токенов, 3000 шагов, ~98M токенов). NVIDIA L4, один сид.", 14, INK2)
legend(40, 104, ["engram", "reread", "full", "local"])

PW, PH = 560, 380
pan = [(40, 130), (640, 130), (40, 570), (640, 570)]

# ---------------------------------------------------------------- A: final loss (dot plot)
x0, y0 = pan[0]
panel_title(x0, y0 + 20, "Качество на длине обучения", "Val loss на PG19, контекст 4096 токенов (меньше — лучше)")
L, R, T, B = x0 + 175, x0 + PW - 30, y0 + 70, y0 + PH - 50
lo, hi = 3.865, 3.910
sx = lambda v: L + (v - lo) / (hi - lo) * (R - L)
for v in [3.87, 3.88, 3.89, 3.90, 3.91]:
    line(sx(v), T - 6, sx(v), B, GRID); t(sx(v), B + 20, f"{v:.2f}", 12, INK2, "middle")
rows = [("reread", 3.8737), ("full", 3.8759), ("engram", 3.8813), ("local", 3.9025)]
step = (B - T) / len(rows)
for i, (k, v) in enumerate(rows):
    y = T + step * (i + 0.5)
    t(L - 14, y + 4.5, NAME[k], 13, INK, "end")
    line(L, y, sx(v), y, "#d9d9d9", 1)
    dot(sx(v), y, COL[k], 7)
    t(sx(v) + 13, y + 4.5, f"{v:.4f}", 12.5, INK, weight=600)
t(x0, B + 42, "Ось начинается с 3.865: разница 0.002–0.03 nats. У вариантов Engram на 9–14% больше параметров.", 11.5, INK2)

# ---------------------------------------------------------------- B: long context
x0, y0 = pan[1]
panel_title(x0, y0 + 20, "Чтение за пределами длины обучения", "Loss по позициям в книгах на 128k токенов; обучение только на 4k")
L, R, T, B = x0 + 50, x0 + PW - 20, y0 + 70, y0 + PH - 50
cats = ["0–4k", "4–8k", "8–16k", "16–32k", "32–64k", "64–128k"]
lo, hi = 3.6, 6.0
sy = lambda v: B - (v - lo) / (hi - lo) * (B - T)
sxc = lambda i: L + 20 + i * (R - L - 40) / (len(cats) - 1)
for v in [3.6, 4.2, 4.8, 5.4, 6.0]:
    line(L, sy(v), R, sy(v), GRID); t(L - 8, sy(v) + 4, f"{v:.1f}", 12, INK2, "end")
for i, c in enumerate(cats):
    t(sxc(i), B + 20, c, 12, INK2, "middle")
xb = (sxc(0) + sxc(1)) / 2
line(xb, T - 8, xb, B, AXIS, 1.2, "4 3"); t(xb + 6, T + 4, "длина обучения", 11.5, INK2)
series = {"full": [3.907, 4.969, 5.45, 5.724, 5.733, 5.93],
          "local": [3.923, 3.997, 3.924, 3.892, 3.904, 3.995],
          "engram": [3.915, 3.997, 3.911, 3.885, 3.896, 3.986]}
for k in ("local", "engram", "full"):
    pts = [(sxc(i), sy(v)) for i, v in enumerate(series[k])]
    poly(pts, COL[k], 2, "6 4" if k == "local" else None)
    for p in pts: dot(*p, COL[k], 4.5 if k != "local" else 3)
t(sxc(5) - 4, sy(5.93) - 12, "Обычный: 5.93", 12.5, INK, "end", 600)
t(sxc(5) - 4, sy(3.986) - 14, "Engram 3.99 · локальное 4.00", 12.5, INK, "end", 600)
t(x0, B + 42, "Обычный трансформер ломается после 4k (RoPE не экстраполирует), Engram стабилен.", 11.5, INK2)

# ---------------------------------------------------------------- C/D: log-x helpers
ctx = [4096, 32768, 131072, 262144]
clab = ["4k", "32k", "128k", "256k"]
def logx(L, R):
    a, b = math.log2(ctx[0]), math.log2(ctx[-1])
    return lambda c: L + 20 + (math.log2(c) - a) / (b - a) * (R - L - 40)

# ---------------------------------------------------------------- C: decode speed
x0, y0 = pan[2]
panel_title(x0, y0 + 20, "Скорость генерации и длина контекста", "Токенов/с, batch 1, по одному токену (больше — лучше)")
L, R, T, B = x0 + 50, x0 + PW - 20, y0 + 70, y0 + PH - 50
sx = logx(L, R)
lo, hi = 0, 150
sy = lambda v: B - (v - lo) / (hi - lo) * (B - T)
for v in range(0, 151, 50):
    line(L, sy(v), R, sy(v), GRID if v else AXIS); t(L - 8, sy(v) + 4, str(v), 12, INK2, "end")
for c, s in zip(ctx, clab): t(sx(c), B + 20, s, 12, INK2, "middle")
sp = {"full": [129, 137, 106, 57], "engram": [76, 77, 73, 78]}
for k in ("full", "engram"):
    pts = [(sx(c), sy(v)) for c, v in zip(ctx, sp[k])]
    poly(pts, COL[k])
    for p in pts: dot(*p, COL[k], 4.5)
t(sx(32768), sy(137) - 12, "Обычный 137", 12.5, INK, "middle", 600)
t(sx(262144) - 4, sy(57) + 22, "Обычный 57", 12.5, INK, "end", 600)
t(sx(262144) - 4, sy(78) - 12, "Engram 78", 12.5, INK, "end", 600)
t(x0, B + 42, "Скорость Engram постоянна; потолок ~76 ток/с задаёт неоптимизированный код.", 11.5, INK2)

# ---------------------------------------------------------------- D: memory (log y)
x0, y0 = pan[3]
panel_title(x0, y0 + 20, "Память контекста в VRAM", "Состояние внимания на последовательность, лог. шкала (меньше — лучше)")
L, R, T, B = x0 + 60, x0 + PW - 20, y0 + 70, y0 + PH - 50
sx = logx(L, R)
lo, hi = math.log10(1), math.log10(10000)
sy = lambda v: B - (math.log10(v) - lo) / (hi - lo) * (B - T)
for v, s in [(1, "1 МБ"), (10, "10 МБ"), (100, "100 МБ"), (1000, "1 ГБ"), (10000, "10 ГБ")]:
    line(L, sy(v), R, sy(v), GRID); t(L - 8, sy(v) + 4, s, 12, INK2, "end")
for c, s in zip(ctx, clab): t(sx(c), B + 20, s, 12, INK2, "middle")
mem = {"full": [68, 516, 2048, 4096], "engram": [1.5, 2.4, 5.8, 10.3]}
for k in ("full", "engram"):
    pts = [(sx(c), sy(v)) for c, v in zip(ctx, mem[k])]
    poly(pts, COL[k])
    for p in pts: dot(*p, COL[k], 4.5)
t(sx(262144) - 10, sy(4096) - 4, "Обычный 4.0 ГБ", 12.5, INK, "end", 600)
t(sx(262144) - 10, sy(10.3) - 10, "Engram 10 МБ", 12.5, INK, "end", 600)
t(x0, B + 42, "В ~400 раз меньше на 256k (2.3 МБ, если энграммы на SSD); разрыв растёт с длиной.", 11.5, INK2)

# ----------------------------------------------------------------footer
t(40, H - 18, "Источник: kotl1n/engram, RESULTS.md (разделы 2, 4–6). Engram: чанк 64, 4 энграммы, top-8 (перечитывание 2 — только панель A); обычный: предвыделенный KV-кэш, SDPA.", 11.5, INK2)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}" role="img" '
       f'aria-label="Engram benchmarks: quality on PG19, long-context loss, generation speed and VRAM versus full attention">'
       f'<rect width="{W}" height="{H}" fill="{BG}"/>' + "".join(out) + "</svg>")
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks.svg")
open(p, "w").write(svg)
print(p)
