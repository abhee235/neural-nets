"""
Chapter 18 — Token Embeddings: the batch-shape figure and the similarity figure.

Teaches:
  batch-shapes.svg        what [batch, seq] -> [batch, seq, dModel] actually
                          means: examples x token positions x numbers per token.
  similarity-emerges.svg  that similarity is LEARNED. cat and dog start as
                          unrelated random rows and end up almost identical,
                          because they are followed by the same words.

Output:
  docs/assets/ch-18/batch-shapes.svg
  docs/assets/ch-18/similarity-emerges.svg

The similarity figure is not a drawing of what training might do — the tiny
model below is actually trained here, with a fixed seed, and the numbers drawn
are the numbers it produced. Run from the repo root:

    python scripts/media/ch-18-shapes-and-similarity.py
"""
import io
import math
import os
import random
import sys
import xml.dom.minidom as minidom

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
NL = chr(10)
OUT = "docs/assets/ch-18/"
os.makedirs(OUT, exist_ok=True)

BG, INK, MUTE = "#faf7f0", "#2c2416", "#8b7355"
BLUE_F, BLUE_S = "#dde8f0", "#1e6091"
RED_F, RED_S = "#f3e6e4", "#a94442"
AMBER_F, AMBER_S = "#fef3c7", "#b45309"
GREY_F, GREY_S = "#eeeae0", "#c9bfa8"
GRN = "#2e7d32"


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def mono(x, y, t, size=10, fill=INK, anchor="start", weight="400"):
    return ('  <text x="%s" y="%s" text-anchor="%s" font-family="monospace" font-size="%s" '
            'font-weight="%s" fill="%s">%s</text>' % (x, y, anchor, size, weight, fill, t))


def cell(x, y, w, h, text, fill, stroke, fs=11, weight="400", sw="1.3", tcol=INK):
    return ['  <rect x="%s" y="%s" width="%s" height="%s" rx="4" fill="%s" stroke="%s" '
            'stroke-width="%s"/>' % (x, y, w, h, fill, stroke, sw),
            mono(x + w / 2.0, y + h / 2.0 + 4, esc(text), fs, tcol, "middle", weight)]


def write(name, body, note):
    open(OUT + name, "w", encoding="utf-8").write(body)
    minidom.parse(OUT + name)
    print("%-26s %s" % (name, note))


ARROW = ('  <defs><marker id="a" markerWidth="9" markerHeight="9" refX="8" refY="3.5" '
         'orient="auto"><path d="M0,0 L8,3.5 L0,7 Z" fill="%s"/></marker></defs>' % BLUE_S)

# ══════════════════ FIGURE — batch-shapes.svg ══════════════════
# The chapter's two example sequences.
BATCH = [[16, 4, 22, 11], [16, 8, 31, 11]]
BSZ, SEQ, DM = len(BATCH), len(BATCH[0]), 4

g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 340" width="720" height="340">',
     '  <rect width="720" height="340" fill="%s" rx="12"/>' % BG, ARROW,
     mono(360, 26, "[batch, seq]  &#8594;  [batch, seq, dModel]", 11, MUTE, "middle", "600"),
     mono(360, 44, "two examples, four tokens each, and one vector of four numbers per token",
          8.5, MUTE, "middle")]

# left: the ids
IX, IY, IW, IH, IG = 46, 116, 40, 28, 5
g.append(mono(IX + (IW * SEQ + IG * (SEQ - 1)) / 2.0, IY - 34, "ids", 9.5, MUTE, "middle", "700"))
g.append(mono(IX + (IW * SEQ + IG * (SEQ - 1)) / 2.0, IY - 18, "[2, 4]", 9, AMBER_S, "middle", "700"))
for b in range(BSZ):
    for s in range(SEQ):
        y = IY + b * (IH + 34)
        g += cell(IX + s * (IW + IG), y, IW, IH, str(BATCH[b][s]), AMBER_F, AMBER_S, 11, "700", "1.5")
    g.append(mono(IX - 10, IY + b * (IH + 34) + IH / 2.0 + 4, "e%d" % b, 8.5, MUTE, "end"))

g.append('  <line x1="245" y1="160" x2="292" y2="160" stroke="%s" stroke-width="1.8" '
         'marker-end="url(#a)"/>' % BLUE_S)
g.append(mono(268, 150, "embedding", 8, MUTE, "middle"))

# right: the embedded batch, one slab per example
OX, OY, CW, CH, CG = 320, 96, 62, 24, 4
g.append(mono(OX + (CW * DM + CG * (DM - 1)) / 2.0, OY - 34, "output", 9.5, MUTE, "middle", "700"))
g.append(mono(OX + (CW * DM + CG * (DM - 1)) / 2.0, OY - 18, "[2, 4, 4]", 9, RED_S, "middle", "700"))
for b in range(BSZ):
    top = OY + b * (SEQ * (CH + CG) + 30)
    g.append(mono(OX - 12, top - 6, "example %d" % b, 8, MUTE, "end"))
    for s in range(SEQ):
        y = top + s * (CH + CG)
        g += cell(OX - 40, y, 30, CH, str(BATCH[b][s]), AMBER_F, AMBER_S, 9, "700", "1.3")
        for d in range(DM):
            g += cell(OX + d * (CW + CG), y, CW, CH, ".  .  .", RED_F, RED_S, 9, "400", "1.2")

g.append(mono(360, 322, "2 &#8594; examples      4 &#8594; tokens per example      4 &#8594; numbers per token",
              9.5, GRN, "middle", "700"))
g.append("</svg>")
write("batch-shapes.svg", NL.join(g) + NL, "[2, 4] ids -> [2, 4, 4] vectors")

# ══════════════════ FIGURE — similarity-emerges.svg ══════════════════
# A real training run, seeded, so the figure is reproducible.
WORDS = ["cat", "dog", "car", "eats", "runs", "drives"]
V, D = len(WORDS), 4
# cat and dog are followed by the SAME two words; car is not.
PAIRS = [(0, 3), (0, 4), (1, 3), (1, 4), (2, 5)]
rng = random.Random(0)

W = [[rng.gauss(0, 1) * 0.02 for _ in range(D)] for _ in range(V)]     # embedding table
U = [[rng.gauss(0, 1) * 0.3 for _ in range(D)] for _ in range(V)]      # output head
bias = [0.0] * V


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb)


def snapshot():
    return {"rows": [W[i][:] for i in range(3)],
            "cd": cosine(W[0], W[1]), "cc": cosine(W[0], W[2])}


BEFORE = snapshot()

# plain Adam, written out so the script depends on nothing
mW = [[0.0] * D for _ in range(V)]; vW = [[0.0] * D for _ in range(V)]
mU = [[0.0] * D for _ in range(V)]; vU = [[0.0] * D for _ in range(V)]
mb = [0.0] * V; vb = [0.0] * V
LR, B1, B2, EPS, STEPS = 0.05, 0.9, 0.999, 1e-8, 400

for step in range(1, STEPS + 1):
    gW = [[0.0] * D for _ in range(V)]
    gU = [[0.0] * D for _ in range(V)]
    gb = [0.0] * V
    for src, tgt in PAIRS:
        h = W[src]                                       # the lookup
        logits = [sum(U[k][d] * h[d] for d in range(D)) + bias[k] for k in range(V)]
        top = max(logits)
        exps = [math.exp(z - top) for z in logits]
        total = sum(exps)
        probs = [e / total for e in exps]
        dlog = [probs[k] - (1.0 if k == tgt else 0.0) for k in range(V)]
        for k in range(V):
            gb[k] += dlog[k]
            for d in range(D):
                gU[k][d] += dlog[k] * h[d]
        for d in range(D):                               # scatter-add into row `src`
            gW[src][d] += sum(U[k][d] * dlog[k] for k in range(V))

    def adam(param, grad, m, v, i, d):
        m[i][d] = B1 * m[i][d] + (1 - B1) * grad[i][d]
        v[i][d] = B2 * v[i][d] + (1 - B2) * grad[i][d] ** 2
        mhat = m[i][d] / (1 - B1 ** step)
        vhat = v[i][d] / (1 - B2 ** step)
        param[i][d] -= LR * mhat / (math.sqrt(vhat) + EPS)

    for i in range(V):
        for d in range(D):
            adam(W, gW, mW, vW, i, d)
            adam(U, gU, mU, vU, i, d)
        mb[i] = B1 * mb[i] + (1 - B1) * gb[i]
        vb[i] = B2 * vb[i] + (1 - B2) * gb[i] ** 2
        bias[i] -= LR * (mb[i] / (1 - B1 ** step)) / (math.sqrt(vb[i] / (1 - B2 ** step)) + EPS)

AFTER = snapshot()

# ── draw it ──
BARW, BARH, BARG = 46, 20, 6
scale_after = max(abs(x) for row in AFTER["rows"] for x in row)


def panel(x0, title, sub, snap, scale, subcol):
    out = [mono(x0 + 160, 82, title, 11, INK, "middle", "700"),
           mono(x0 + 160, 98, sub, 9, subcol, "middle", "600")]
    for i, name in enumerate(("cat", "dog", "car")):
        y = 124 + i * 46
        out.append(mono(x0 + 34, y + BARH / 2.0 + 4, name, 10.5, INK, "end", "700"))
        for d in range(D):
            val = snap["rows"][i][d]
            cx = x0 + 46 + d * (BARW + BARG) + BARW / 2.0
            # a signed bar: right of centre is positive, left is negative
            w = abs(val) / scale * (BARW / 2.0 - 1)
            out.append('  <rect x="%s" y="%s" width="%s" height="%s" rx="2" fill="%s" opacity="0.9"/>'
                       % (cx if val >= 0 else cx - w, y + 3, max(w, 0.6), BARH - 6,
                          BLUE_S if val >= 0 else RED_S))
            out.append('  <line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="0.8"/>'
                       % (cx, y + 1, cx, y + BARH - 1, "#c9bfa8"))
        out.append(mono(x0 + 46 + D * (BARW + BARG) + 8, y + BARH / 2.0 + 4,
                        "  ".join("%+.2f" % v for v in snap["rows"][i]), 7.5, MUTE))
    ly = 124 + 3 * 46 + 6
    for label, key, good in (("cos(cat, dog)", "cd", True), ("cos(cat, car)", "cc", False)):
        out.append(mono(x0 + 34, ly + 12, label, 9, MUTE, "end", "600"))
        strong = (snap[key] > 0.9) if good else (snap[key] < -0.5)
        out.append(mono(x0 + 44, ly + 12, "%+.4f" % snap[key], 10.5,
                        GRN if strong else INK, "start", "700" if strong else "400"))
        ly += 18
    return out


H = 340
g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 %d" width="720" height="%d">' % (H, H),
     '  <rect width="720" height="%d" fill="%s" rx="12"/>' % (H, BG),
     mono(360, 26, "similarity is learned, not stored in the id", 11, MUTE, "middle", "600"),
     mono(360, 44, "training task: cat and dog are both followed by \"eats\" and \"runs\"; car is followed by \"drives\"",
          8.5, MUTE, "middle"),
     mono(360, 60, "each bar is one of the four numbers in that token's row &#8212; right of the line is positive",
          8, MUTE, "middle"),
     '  <line x1="360" y1="72" x2="360" y2="%d" stroke="#e0d5c0" stroke-width="1.5"/>' % (H - 34)]
g += panel(14, "before training", "random rows, no structure", BEFORE,
           max(abs(x) for row in BEFORE["rows"] for x in row), MUTE)
g += panel(376, "after 400 steps", "cat and dog have converged", AFTER, scale_after, GRN)
g.append(mono(360, H - 14, "nobody wrote down that a cat is like a dog &#8212; the rows moved there on their own",
              9, GRN, "middle", "700"))
g.append("</svg>")
write("similarity-emerges.svg", NL.join(g) + NL,
      "cos(cat,dog) %+.4f -> %+.4f   cos(cat,car) %+.4f -> %+.4f"
      % (BEFORE["cd"], AFTER["cd"], BEFORE["cc"], AFTER["cc"]))
