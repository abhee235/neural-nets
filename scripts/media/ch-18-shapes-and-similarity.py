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
# The chapter's two example sequences, both real Ch 17 encodings (vocabSize 23):
#   "low lower"   ->  [16, 4, 22, 11]     low  ' '  lowe  r
#   "low lowest"  ->  [16, 4, 16, 18]     low  ' '  low   est
BATCH = [[16, 4, 22, 11], [16, 4, 16, 18]]
assert all(0 <= i < 23 for row in BATCH for i in row), "every id must be a row of the 23-row table"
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
WORDS = ["cat", "dog", "car", "sat", "ran", "drove"]
V, D = len(WORDS), 4
# "The cat sat" / "The cat ran" / "The dog sat" / "The dog ran" / "The car drove".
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


def forward_detail(src):
    """logits, probabilities and loss for one pair, at the current parameters."""
    h = W[src]
    logits = [sum(U[k][d] * h[d] for d in range(D)) + bias[k] for k in range(V)]
    top = max(logits)
    exps = [math.exp(z - top) for z in logits]
    total = sum(exps)
    return logits, [e / total for e in exps]


STEP0_SRC, STEP0_TGT = PAIRS[0]                      # cat -> sat
S0_LOGITS, S0_PROBS = forward_detail(STEP0_SRC)
S0_LOSS = -math.log(S0_PROBS[STEP0_TGT])
S0_ROW = W[STEP0_SRC][:]

# plain Adam, written out so the script depends on nothing
mW = [[0.0] * D for _ in range(V)]; vW = [[0.0] * D for _ in range(V)]
mU = [[0.0] * D for _ in range(V)]; vU = [[0.0] * D for _ in range(V)]
mb = [0.0] * V; vb = [0.0] * V
S0_GRAD = None
S1_ROW = None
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

    if step == 1:
        S0_GRAD = gW[STEP0_SRC][:]                   # the gradient that reached "cat"
    for i in range(V):
        for d in range(D):
            adam(W, gW, mW, vW, i, d)
            adam(U, gU, mU, vU, i, d)
        mb[i] = B1 * mb[i] + (1 - B1) * gb[i]
        vb[i] = B2 * vb[i] + (1 - B2) * gb[i] ** 2
        bias[i] -= LR * (mb[i] / (1 - B1 ** step)) / (math.sqrt(vb[i] / (1 - B2 ** step)) + EPS)

    if step == 1:
        S1_ROW = W[STEP0_SRC][:]                     # the row after one update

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
     mono(360, 44, "training task: cat and dog are both followed by \"sat\" and \"ran\"; car is followed by \"drove\"",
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

# ══════════════════ FIGURE — where-the-loss-comes-from.svg ══════════════════
# The very first training step, before anything has been learned. Every number
# here is the seeded run above at step 0.
CX = 360
g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 662" width="720" height="662">',
     '  <rect width="720" height="662" fill="%s" rx="12"/>' % BG,
     '  <defs><marker id="d" markerWidth="9" markerHeight="9" refX="4" refY="8" orient="auto">'
     '<path d="M0,0 L8,0 L4,8 Z" fill="%s"/></marker>'
     '<marker id="u" markerWidth="9" markerHeight="9" refX="4" refY="0" orient="auto">'
     '<path d="M0,8 L8,8 L4,0 Z" fill="%s"/></marker></defs>' % (BLUE_S, RED_S),
     mono(CX, 26, "where the loss comes from when nothing has been learned yet",
          11, MUTE, "middle", "600"),
     mono(CX, 44, "the training text supplies its own target &#8212; nobody labelled what a cat is",
          8.5, MUTE, "middle")]


def down(y1, y2, x=CX):
    return ('  <line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="1.6" '
            'marker-end="url(#d)"/>' % (x, y1, x, y2, BLUE_S))


# the sentence, and the free label it hands over
g += cell(CX - 92, 62, 184, 28, '"The cat sat"', "#fff", GREY_S, 12, "700", "1.4")
g.append(down(90, 112))
g += cell(CX - 168, 114, 150, 26, 'input:  "cat"', AMBER_F, AMBER_S, 10.5, "700", "1.4")
g += cell(CX + 18, 114, 150, 26, 'target: "sat"', "#e8f0e4", GRN, 10.5, "700", "1.4")
g.append(mono(CX - 178, 131, "the word before", 8, MUTE, "end"))
g.append(mono(CX + 178, 131, "the word that actually followed", 8, MUTE))

g.append(down(140, 164, CX - 93))
g.append(mono(CX - 86, 156, "lookup row %d" % STEP0_SRC, 8, MUTE))
ROWY = 166
for d in range(D):
    g += cell(CX - 168 + d * 78, ROWY, 72, 26, "%+.4f" % S0_ROW[d], RED_F, RED_S, 10, "700", "1.4")
g.append(mono(CX, ROWY + 42, "random numbers &#8212; this row has learned nothing at all yet",
              8.5, RED_S, "middle", "700"))

g.append(down(ROWY + 50, 232))
g += cell(CX - 92, 234, 184, 26, "rest of the network", BLUE_F, BLUE_S, 10.5, "700", "1.4")
g.append(down(260, 286))

# the model's guess
BY, BH, BW = 300, 62, 62
g.append(mono(CX, BY - 8, "what the model thinks comes next", 9, MUTE, "middle", "600"))
for k in range(V):
    x = CX - 3 * (BW + 6) + k * (BW + 6) + 3
    h = S0_PROBS[k] / 0.35 * BH
    hot = k == STEP0_TGT
    g.append('  <rect x="%s" y="%s" width="%s" height="%s" rx="3" fill="%s" stroke="%s" '
             'stroke-width="%s"/>' % (x, BY + 12 + (BH - h), BW, h,
                                      "#e8f0e4" if hot else BLUE_F, GRN if hot else BLUE_S,
                                      "2" if hot else "1.2"))
    g.append(mono(x + BW / 2.0, BY + 12 + BH + 13, esc(WORDS[k]), 9,
                  GRN if hot else MUTE, "middle", "700" if hot else "400"))
    g.append(mono(x + BW / 2.0, BY + 12 + BH + 25, "%.3f" % S0_PROBS[k], 8.5,
                  GRN if hot else MUTE, "middle", "700" if hot else "400"))
g.append(mono(CX, BY + 12 + BH + 42,
              "every word gets about 1/6 = 0.167 &#8212; the model has no idea, and that is fine",
              8.5, MUTE, "middle"))

g.append(down(BY + 12 + BH + 50, BY + 12 + BH + 74))
LY = BY + 12 + BH + 76
g += cell(CX - 150, LY, 300, 30, "loss  =  -ln(%.3f)  =  %.4f" % (S0_PROBS[STEP0_TGT], S0_LOSS),
          AMBER_F, AMBER_S, 12, "700", "1.6")
g.append(mono(CX, LY + 46, "ln(6) = %.4f, so this is exactly the loss of a model that knows nothing"
              % math.log(V), 8.5, MUTE, "middle"))

# backward
g.append('  <line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="1.6" '
         'stroke-dasharray="4 3" marker-end="url(#u)"/>' % (CX + 250, LY + 6, CX + 250, ROWY + 30, RED_S))
g.append(mono(CX + 258, (LY + ROWY) / 2.0 + 16, "backward()", 8.5, RED_S, "start", "700"))
GY = LY + 62
g.append(mono(CX, GY + 14, "the gradient that reaches row %d" % STEP0_SRC, 9, MUTE, "middle", "600"))
for d in range(D):
    g += cell(CX - 168 + d * 78, GY + 22, 72, 26, "%+.4f" % S0_GRAD[d], "#fff", RED_S, 10, "700", "1.4")
g.append(mono(CX, GY + 66, "the row after one optimizer step", 9, MUTE, "middle", "600"))
for d in range(D):
    g += cell(CX - 168 + d * 78, GY + 74, 72, 26, "%+.4f" % S1_ROW[d], "#e8f0e4", GRN, 10, "700", "1.4")

g.append(mono(CX, 646, "nothing compared cat with dog. the only question asked was: "
              "did the model predict the next word?", 9, GRN, "middle", "700"))
g.append("</svg>")
write("where-the-loss-comes-from.svg", NL.join(g) + NL,
      "step 0: p(sat)=%.3f, loss=%.4f, ln(6)=%.4f" % (S0_PROBS[STEP0_TGT], S0_LOSS, math.log(V)))
print("  row before %s" % ["%+.4f" % x for x in S0_ROW])
print("  gradient   %s" % ["%+.4f" % x for x in S0_GRAD])
print("  row after  %s" % ["%+.4f" % x for x in S1_ROW])
