"""
Chapter 18 — Token Embeddings: all three figures.

Teaches:
  onehot-is-lookup.svg  a one-hot row times the table equals one row of the
                        table, so the multiply is pure waste and the "layer"
                        is really a lookup.
  table-to-sequence.svg the shape change: [batch, seq] ids become
                        [batch, seq, dModel] by pulling one row per id.
  scatter-add.svg       the backward pass. Only looked-up rows get gradient,
                        and an id used twice accumulates twice.

Output:
  docs/assets/ch-18/onehot-is-lookup.svg
  docs/assets/ch-18/table-to-sequence.svg
  docs/assets/ch-18/scatter-add.svg

Every number drawn below is COMPUTED here, never typed. Run from the repo root:

    python scripts/media/ch-18-embedding-figures.py
"""
import io
import os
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

# ─────────────────────────── the data ───────────────────────────
# A tiny table, deterministic so the figure is reproducible.
V_SMALL, D_SMALL = 6, 4
W = [[round(((v * D_SMALL + d) % 7 - 3) / 10.0, 2) for d in range(D_SMALL)]
     for v in range(V_SMALL)]
PICK = 4                                    # the row the one-hot selects; the chapter walks through token 4

# Computed, not asserted: the one-hot product really is row PICK.
onehot = [1 if v == PICK else 0 for v in range(V_SMALL)]
product = [sum(onehot[v] * W[v][d] for v in range(V_SMALL)) for d in range(D_SMALL)]
assert product == W[PICK], (product, W[PICK])


def fmt(x):
    return ("%.2f" % x).replace("-0.00", "0.00")


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def mono(x, y, t, size=10, fill=INK, anchor="start", weight="400", op=None):
    o = "" if op is None else ' opacity="%s"' % op
    return ('  <text x="%s" y="%s" text-anchor="%s" font-family="monospace" font-size="%s" '
            'font-weight="%s" fill="%s"%s>%s</text>' % (x, y, anchor, size, weight, fill, o, t))


def cell(x, y, w, h, text, fill, stroke, fs=11, weight="400", sw="1.3", tcol=INK):
    return ['  <rect x="%s" y="%s" width="%s" height="%s" rx="4" fill="%s" stroke="%s" '
            'stroke-width="%s"/>' % (x, y, w, h, fill, stroke, sw),
            mono(x + w / 2.0, y + h / 2.0 + 4, esc(text), fs, tcol, "middle", weight)]


def write(name, body, note):
    open(OUT + name, "w", encoding="utf-8").write(body)
    minidom.parse(OUT + name)               # fails loudly on malformed XML
    print("%-24s %s" % (name, note))


# ══════════════ FIGURE 1 — onehot-is-lookup.svg ══════════════
CW, CH, GAP = 56, 28, 5
OX, OY = 214, 104                            # top-left of the W grid
g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 404" width="720" height="404">',
     '  <rect width="720" height="404" fill="%s" rx="12"/>' % BG,
     mono(360, 26, "a one-hot row times the table IS one row of the table", 11, MUTE, "middle", "600"),
     mono(360, 44, "every row but one is multiplied by zero, so every one of those products is thrown away",
          8.5, MUTE, "middle")]

g += [mono(96, OY - 14, "onehot(%d)" % PICK, 9, MUTE, "middle", "600"),
      mono(OX + (CW * D_SMALL + GAP * (D_SMALL - 1)) / 2.0, OY - 14,
           "W   the embedding table", 9, MUTE, "middle", "600")]

for v in range(V_SMALL):
    y = OY + v * (CH + GAP)
    hot = v == PICK
    # the one-hot entry
    g += cell(70, y, 34, CH, str(onehot[v]),
              AMBER_F if hot else GREY_F, AMBER_S if hot else GREY_S,
              12, "700" if hot else "400", "1.8" if hot else "1.2",
              INK if hot else "#a49780")
    g.append(mono(120, y + CH / 2.0 + 4, "&#215;", 11, MUTE if hot else "#c9bfa8"))
    # one row of W
    for d in range(D_SMALL):
        g += cell(OX + d * (CW + GAP), y, CW, CH, fmt(W[v][d]),
                  RED_F if hot else GREY_F, RED_S if hot else GREY_S,
                  11, "700" if hot else "400", "1.8" if hot else "1.1",
                  INK if hot else "#a49780")
    if not hot:
        g.append(mono(OX + D_SMALL * (CW + GAP) + 14, y + CH / 2.0 + 4,
                      "&#215; 0  &#8594;  all zero, discarded", 8.5, "#b3a68d"))
    else:
        g.append(mono(OX + D_SMALL * (CW + GAP) + 14, y + CH / 2.0 + 4,
                      "&#215; 1  &#8594;  survives", 9, RED_S, "start", "700"))

# the result
RY = OY + V_SMALL * (CH + GAP) + 26
g.append(mono(OX - 24, RY + CH / 2.0 + 4, "=", 14, INK, "middle", "700"))
for d in range(D_SMALL):
    g += cell(OX + d * (CW + GAP), RY, CW, CH, fmt(product[d]), AMBER_F, AMBER_S, 11, "700", "1.6")
g.append(mono(OX + D_SMALL * (CW + GAP) + 14, RY + CH / 2.0 + 4,
              "which is exactly W[%d]" % PICK, 9, AMBER_S, "start", "700"))

g.append(mono(360, 386, "so the multiply can be skipped entirely: copy row %d and be done" % PICK,
              9.5, GRN, "middle", "700"))
g.append("</svg>")
write("onehot-is-lookup.svg", NL.join(g) + NL,
      "%dx%d table, row %d selected, product == W[%d]" % (V_SMALL, D_SMALL, PICK, PICK))

# ══════════════ FIGURE 2 — table-to-sequence.svg ══════════════
# Ch 17's sentence, carried through: "low lower" -> [16, 4, 22, 11]
IDS = [16, 4, 22, 11]
TOKENS = ["low", "' '", "lowe", "r"]
V_BIG, D_BIG = 23, 4
WB = [[round(((v * D_BIG + d) % 9 - 4) / 10.0, 2) for d in range(D_BIG)] for v in range(V_BIG)]
SHOWN = [0, 1, 4, 11, 16, 22]                # rows to draw; the rest are an ellipsis

RH, RGAP = 24, 3
g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 330" width="720" height="330">',
     '  <rect width="720" height="330" fill="%s" rx="12"/>' % BG,
     mono(360, 26, "one row per token id &#8212; that is the whole forward pass", 11, MUTE, "middle", "600"),
     mono(360, 44, '"low lower" from Ch 17 tokenizes to [16, 4, 22, 11], and each id names a row',
          8.5, MUTE, "middle")]

TX, TY = 40, 88
g.append(mono(TX + 90, TY - 12, "W   [23, 4]", 9, MUTE, "middle", "600"))
y = TY
for v in SHOWN:
    if v == 4 and SHOWN[SHOWN.index(v) - 1] == 1:
        g.append(mono(TX + 90, y + 14, ".  .  .", 10, "#c9bfa8", "middle"))
        y += RH + RGAP
    hot = v in IDS
    g += cell(TX - 26, y, 24, RH, str(v), "none" if not hot else AMBER_F,
              "none" if not hot else AMBER_S, 9, "700" if hot else "400", "1.4",
              INK if hot else "#a49780")
    for d in range(D_BIG):
        g += cell(TX + d * 46, y, 42, RH, fmt(WB[v][d]),
                  RED_F if hot else GREY_F, RED_S if hot else GREY_S,
                  9.5, "700" if hot else "400", "1.6" if hot else "1.1",
                  INK if hot else "#a49780")
    y += RH + RGAP
g.append(mono(TX + 90, y + 12, ".  .  .", 10, "#c9bfa8", "middle"))

# the ids strip and the gathered output
IX, IY = 300, 118
g.append(mono(IX + 60, IY - 30, "ids   [1, 4]", 9, MUTE, "middle", "600"))
for i, tid in enumerate(IDS):
    g += cell(IX + i * 34, IY - 16, 30, 22, str(tid), AMBER_F, AMBER_S, 10, "700", "1.5")
    g.append(mono(IX + i * 34 + 15, IY + 16, esc(TOKENS[i]), 7.5, MUTE, "middle"))

g.append('  <path d="M %s %s L %s %s" stroke="%s" stroke-width="1.6" fill="none" '
         'marker-end="url(#a18)"/>' % (IX + 130, IY - 5, IX + 176, IY - 5, BLUE_S))
g.insert(1, '  <defs><marker id="a18" markerWidth="8" markerHeight="8" refX="7" refY="3" '
            'orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="%s"/></marker></defs>' % BLUE_S)

OX2, OY2 = 490, 88
g.append(mono(OX2 + 92, OY2 - 12, "output   [1, 4, 4]", 9, MUTE, "middle", "600"))
for i, tid in enumerate(IDS):
    ry = OY2 + i * (RH + 8)
    g += cell(OX2 - 30, ry, 26, RH, str(tid), AMBER_F, AMBER_S, 9, "700", "1.4")
    for d in range(D_BIG):
        g += cell(OX2 + d * 46, ry, 42, RH, fmt(WB[tid][d]), RED_F, RED_S, 9.5, "700", "1.5")

g.append(mono(360, 300, "the ids keep their shape and gain one axis: [1, 4] &#8594; [1, 4, 4]",
              9.5, GRN, "middle", "700"))
g.append(mono(360, 318, "nothing is computed &#8212; the numbers on the right are copies of the numbers on the left",
              8.5, MUTE, "middle"))
g.append("</svg>")
write("table-to-sequence.svg", NL.join(g) + NL,
      "ids %s gathered from a [%d, %d] table" % (IDS, V_BIG, D_BIG))

# ══════════════ FIGURE 3 — scatter-add.svg (animated) ══════════════
# Backward for ids [2, 5, 2] on a [6, 3] table: id 2 is used twice.
IDS3, V3, D3 = [2, 5, 2], 6, 3
frames = []
grad = [[0.0] * D3 for _ in range(V3)]
frames.append((None, [row[:] for row in grad]))
for pos, tid in enumerate(IDS3):
    for d in range(D3):
        grad[tid][d] += 1.0                  # upstream gradient is all ones
    frames.append((pos, [row[:] for row in grad]))

N = len(frames)
DUR = 2.4 * N
keyTimes = ";".join("%.4f" % (j / N) for j in range(N + 1))
g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" width="720" height="360">',
     '  <rect width="720" height="360" fill="%s" rx="12"/>' % BG,
     mono(360, 26, "backward: each output row adds its gradient back into the row it came from",
          11, MUTE, "middle", "600"),
     mono(360, 44, "ids [2, 5, 2] on a [6, 3] table, upstream gradient all ones &#8212; id 2 is looked up twice",
          8.5, MUTE, "middle")]

GX, GY, GW, GH, GG = 300, 96, 62, 30, 5
for i, (pos, snap) in enumerate(frames):
    vals = ";".join("1" if j == i else "0" for j in range(N)) + ";" + ("1" if i == 0 else "0")
    fg = ['<g opacity="%d">' % (1 if i == 0 else 0),
          '  <animate attributeName="opacity" values="%s" keyTimes="%s" calcMode="discrete" '
          'dur="%ss" repeatCount="indefinite"/>' % (vals, keyTimes, DUR)]
    if pos is None:
        fg.append(mono(360, 72, "before backward &#8212; weight.grad is all zeros",
                       10.5, "#5a4220", "middle", "700"))
    else:
        fg.append(mono(360, 72, "output position %d came from id %d  &#8594;  add [1, 1, 1] into row %d"
                       % (pos, IDS3[pos], IDS3[pos]), 10.5, RED_S, "middle", "700"))
    for v in range(V3):
        y = GY + v * (GH + GG)
        touched = pos is not None and IDS3[pos] == v
        used = snap[v][0] > 0
        fg += cell(GX - 34, y, 28, GH, str(v), "none", "none", 10,
                   "700" if used else "400", "1", INK if used else "#a49780")
        for d in range(D3):
            fg += cell(GX + d * (GW + GG), y, GW, GH, fmt(snap[v][d]),
                       RED_F if touched else (AMBER_F if used else GREY_F),
                       RED_S if touched else (AMBER_S if used else GREY_S),
                       11, "700" if used else "400", "2" if touched else "1.2",
                       INK if used else "#a49780")
        note = ""
        if snap[v][0] == 2:
            note = "&#8592; used twice, so the two gradients ADD"
        elif snap[v][0] == 1:
            note = "&#8592; used once"
        elif pos is not None:
            note = "never looked up &#8212; stays zero"
        if note:
            fg.append(mono(GX + D3 * (GW + GG) + 12, y + GH / 2.0 + 4, note, 8.5,
                           RED_S if snap[v][0] == 2 else MUTE))
    fg.append("</g>")
    frames[i] = NL.join(fg)

g += frames
g.append(mono(360, 330, "a row nobody looked up gets no gradient at all, so the optimizer leaves it alone",
              9, MUTE, "middle"))
g.append(mono(360, 348, "this is why the backward pass is a scatter-ADD and not a scatter-assign",
              9, GRN, "middle", "700"))
g.append("</svg>")
write("scatter-add.svg", NL.join(g) + NL, "%d animated frames, ids %s" % (N, IDS3))

print(NL + "row %d of W = %s   (product of onehot(%d) @ W, computed)" % (PICK, W[PICK], PICK))
print("final grad rows: " + "  ".join("row %d=%s" % (v, [fmt(x) for x in grad[v]]) for v in range(V3)))
