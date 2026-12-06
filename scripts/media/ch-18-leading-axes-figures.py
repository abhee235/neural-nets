"""
Chapter 18a — The Autograd Upgrade: three figures about leading axes.

Teaches:
  matmul-per-entry.svg   a matmul only looks at the last two axes. A leading
                         axis is a list of independent problems: entry 0 and
                         entry 1 are two ordinary matmuls that never mix.
  swap-last-two.svg      in the backward pass, B-transpose for a stack means
                         swap the last two axes. Reversing every axis moves
                         the batch axis to the end and mixes the entries.
  shared-weight-sum.svg  a weight shared by every entry collects the SUM of
                         every entry's gradient contribution: the "used twice,
                         so add" rule of scatter-add, once per entry.

Output:
  docs/assets/ch-18/matmul-per-entry.svg
  docs/assets/ch-18/swap-last-two.svg
  docs/assets/ch-18/shared-weight-sum.svg

Every number drawn below is COMPUTED here, never typed. Run from the repo root:

    python scripts/media/ch-18-leading-axes-figures.py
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
GRN, GRN_F = "#2e7d32", "#e8f0e4"
FAINT, DIVIDER = "#a49780", "#e0d5c0"
SUP_T = "&#7488;"                            # superscript T, as in the Ch 10 figure


# ─────────────────────────── the maths ───────────────────────────
def matmul(a, b):
    """Chapter 04's 2-D matmul: Z[i][j] = sum over k of a[i][k] * b[k][j]."""
    inner = len(b)
    assert all(len(row) == inner for row in a), "inner dims mismatch"
    return [[sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(len(b[0]))]
            for i in range(len(a))]


def matmul_stack(a, b):
    """The 3-D rule written out: Z[e, i, j] = sum over k of A[e, i, k] * B[e, k, j].
    Nothing in it ever pairs one entry e with another."""
    entries, rows, inner = shape_of(a)
    entries_b, inner_b, cols = shape_of(b)
    assert entries == entries_b and inner == inner_b
    return [[[sum(a[e][i][k] * b[e][k][j] for k in range(inner)) for j in range(cols)]
             for i in range(rows)] for e in range(entries)]


def transpose2d(m):
    return [[m[i][j] for i in range(len(m))] for j in range(len(m[0]))]


def shape_of(t):
    s = []
    while isinstance(t, list):
        s.append(len(t))
        t = t[0]
    return s


def product(xs):
    out = 1
    for x in xs:
        out *= x
    return out


def strides_of(shape):
    """Row-major strides, as in Ch 01: the last axis moves fastest."""
    out = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        out[d] = out[d + 1] * shape[d + 1]
    return out


def unravel(flat, shape):
    idx = []
    for st in strides_of(shape):
        idx.append(flat // st)
        flat %= st
    return idx


def permute(shape, data, perm):
    """transpose with an axis order: output axis d is input axis perm[d]."""
    out_shape = [shape[p] for p in perm]
    in_strides = strides_of(shape)
    out = []
    for flat in range(product(out_shape)):
        idx = unravel(flat, out_shape)
        src = [0] * len(shape)
        for d, p in enumerate(perm):
            src[p] = idx[d]
        out.append(data[sum(i * st for i, st in zip(src, in_strides))])
    return out_shape, out


def matmul_batch_check(a_shape, b_shape):
    """matMulBatch's own shape checks, in its order (src/tensor/linalg.ts)."""
    if a_shape[-1] != b_shape[-2]:
        return None, "matMulBatch inner dims mismatch: %d vs %d" % (a_shape[-1], b_shape[-2])
    for ax in range(len(a_shape) - 2):
        if a_shape[ax] != b_shape[ax]:
            return None, ("matMulBatch batch dims mismatch at axis %d: %d vs %d"
                          % (ax, a_shape[ax], b_shape[ax]))
    return a_shape[:-1] + [b_shape[-1]], None


def shp(s):
    return "[" + ", ".join(str(x) for x in s) + "]"


# ─────────────────────────── the data ───────────────────────────
# The chapter's example: entry 0 is Chapter 10's GRAPH 2, entry 1 is new.
B10 = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]          # Chapter 10's B
A = [[[1, 2, 3], [4, 5, 6]],                                  # entry 0: Chapter 10's A
     [[1, 0, 1], [0, 2, 0]]]                                  # entry 1
B = [B10, [[1] * 4 for _ in range(3)]]                        # entry 1 is all ones

Z = [matmul(A[e], B[e]) for e in range(2)]                    # one ordinary matmul per entry
assert Z == matmul_stack(A, B), "per-entry matmul and the 3-D rule disagree"
assert Z == [[[38, 44, 50, 56], [83, 98, 113, 128]],
             [[2, 2, 2, 2], [2, 2, 2, 2]]], Z
assert (shape_of(A), shape_of(B), shape_of(Z)) == ([2, 2, 3], [2, 3, 4], [2, 2, 4])
# "entry 1 changed nothing in entry 0": replace entry 1 entirely, entry 0 is untouched.
assert matmul_stack([A[0], [[7, 7, 7], [7, 7, 7]]], [B[0], [[3] * 4] * 3])[0] == Z[0]

# Figure B: the test shapes, where every size is different.
A_TEST, B_TEST = [2, 3, 4], [2, 4, 5]
AXES = ["batch", "rows", "cols"]
REVERSE = list(reversed(range(len(B_TEST))))                  # what transpose(B) does
SWAP = [0, 2, 1]                                              # transpose(B, [0, 2, 1])
TAGS = [tuple(unravel(f, B_TEST)) for f in range(product(B_TEST))]   # (entry, row, col)
WRONG_SHAPE, WRONG = permute(B_TEST, TAGS, REVERSE)
RIGHT_SHAPE, RIGHT = permute(B_TEST, TAGS, SWAP)
WRONG_AXES = [AXES[p] for p in REVERSE]
RIGHT_AXES = [AXES[p] for p in SWAP]
assert WRONG_SHAPE == [5, 4, 2] and RIGHT_SHAPE == [2, 5, 4], (WRONG_SHAPE, RIGHT_SHAPE)
assert all(WRONG[f][0] == unravel(f, WRONG_SHAPE)[2] for f in range(len(WRONG))), \
    "reverse-all should put the entry index on the LAST axis"
assert all(RIGHT[f] == (lambda e, j, i: (e, i, j))(*unravel(f, RIGHT_SHAPE))
           for f in range(len(RIGHT))), "swap-last-two should give out[e][j][i] = B[e][i][j]"

Z_TEST, _ = matmul_batch_check(A_TEST, B_TEST)                # dZ has Z's shape
DA_RIGHT, ERR_RIGHT = matmul_batch_check(Z_TEST, RIGHT_SHAPE)
_, ERR_WRONG = matmul_batch_check(Z_TEST, WRONG_SHAPE)
assert Z_TEST == [2, 3, 5] and DA_RIGHT == A_TEST and ERR_RIGHT is None
assert ERR_WRONG == "matMulBatch inner dims mismatch: 5 vs 4", ERR_WRONG

# Figure C: the same A, one shared W (Chapter 10's B), L = sum(Z), so dZ is all ones.
W = [row[:] for row in B10]
ZW = [matmul(A[e], W) for e in range(2)]
assert ZW[0] == Z[0] and ZW[1] == [[10, 12, 14, 16], [10, 12, 14, 16]], ZW
DZ = [[[1] * 4 for _ in range(2)] for _ in range(2)]
AT = [transpose2d(A[e]) for e in range(2)]
CONTRIB = [matmul(AT[e], DZ[e]) for e in range(2)]            # A[e]^T @ dZ[e]
assert CONTRIB[0] == [[5] * 4, [7] * 4, [9] * 4], CONTRIB[0]
assert CONTRIB[1] == [[1] * 4, [2] * 4, [1] * 4], CONTRIB[1]

W_GRAD = [[0] * 4 for _ in range(3)]
SNAPS = [(None, [row[:] for row in W_GRAD])]
for e in range(2):
    for k in range(3):
        for j in range(4):
            W_GRAD[k][j] += CONTRIB[e][k][j]                 # the += : W is used once per entry
    SNAPS.append((e, [row[:] for row in W_GRAD]))
assert W_GRAD == [[6] * 4, [9] * 4, [10] * 4], W_GRAD

# Check 1: flatten A's leading axis to [4, 3] and use the plain 2-D formula.
A_FLAT = A[0] + A[1]
assert matmul(transpose2d(A_FLAT), [[1] * 4 for _ in range(4)]) == W_GRAD
# Check 2: L is linear in W, so nudging one weight by 1 moves L by exactly its gradient.


def loss(wm):
    return sum(sum(sum(row) for row in matmul(A[e], wm)) for e in range(2))


for k in range(3):
    for j in range(4):
        nudged = [row[:] for row in W]
        nudged[k][j] += 1
        assert loss(nudged) - loss(W) == W_GRAD[k][j], (k, j)


# ─────────────────────────── drawing ───────────────────────────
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


def box(x, y, w, h, fill, stroke, sw="1"):
    return ('  <rect x="%s" y="%s" width="%s" height="%s" rx="3" fill="%s" stroke="%s" '
            'stroke-width="%s"/>' % (x, y, w, h, fill, stroke, sw))


def span(t, fill, weight="700"):
    return '<tspan fill="%s" font-weight="%s">%s</tspan>' % (fill, weight, t)


def subscript(base, low, rest):
    """base with a lowered small letter, then the rest of the line back on the baseline."""
    return ('%s<tspan dy="3" font-size="7">%s</tspan><tspan dy="-3">%s</tspan>'
            % (base, low, rest))


def marker(mid, colour):
    return ('<marker id="%s" markerWidth="9" markerHeight="9" refX="8" refY="3.5" '
            'orient="auto"><path d="M0,0 L8,3.5 L0,7 Z" fill="%s"/></marker>' % (mid, colour))


def arrow(x1, y1, x2, y2, colour, mid, sw="1.6"):
    return ('  <line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="%s" '
            'marker-end="url(#%s)"/>' % (x1, y1, x2, y2, colour, sw, mid))


def write(name, body, note):
    open(OUT + name, "w", encoding="utf-8").write(body)
    minidom.parse(OUT + name)               # fails loudly on malformed XML
    print("%-24s %s" % (name, note))


def head(h):
    return ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 %d" width="720" height="%d">'
            % (h, h),
            '  <rect width="720" height="%d" fill="%s" rx="12"/>' % (h, BG)]


# ══════════════ FIGURE A — matmul-per-entry.svg ══════════════
CA, CZ, CH, GAP = 34, 40, 24, 4             # cell width for A and B, for Z; height; gap
OPW = 36                                    # room for the @ and = between matrices


def block_w(cols, cw):
    return cols * cw + (cols - 1) * GAP


def block_h(rows):
    return rows * CH + (rows - 1) * GAP


AW, BW, ZWID = block_w(3, CA), block_w(4, CA), block_w(4, CZ)
AX = 148
BX = AX + AW + OPW
ZX = BX + BW + OPW
PILL_X = 80                                 # centre of the "entry b" label column
BAND_TOP = [88, 228]
H = 372

g = head(H)
g += [mono(360, 26, "A %s  @  B %s  &#8594;  Z %s" % (shp(shape_of(A)), shp(shape_of(B)), shp(shape_of(Z))),
           11, MUTE, "middle", "600"),
      mono(360, 44, "a matmul only looks at the last two axes &#8212; the leading axis is a list of separate problems",
           8.5, MUTE, "middle")]

for e in range(2):
    top = BAND_TOP[e]
    mid = top + block_h(3) / 2.0
    a_top = mid - block_h(2) / 2.0
    # the shape of each matrix in this entry
    g += [mono(AX + AW / 2.0, top - 10, "A[%d]  %s" % (e, span(shp(shape_of(A[e])), BLUE_S)),
               9, MUTE, "middle", "600"),
          mono(BX + BW / 2.0, top - 10, "B[%d]  %s" % (e, span(shp(shape_of(B[e])), BLUE_S)),
               9, MUTE, "middle", "600"),
          mono(ZX + ZWID / 2.0, top - 10, "Z[%d]  %s" % (e, span(shp(shape_of(Z[e])), GRN)),
               9, MUTE, "middle", "600")]
    for i in range(2):
        for k in range(3):
            g += cell(AX + k * (CA + GAP), a_top + i * (CH + GAP), CA, CH, str(A[e][i][k]),
                      BLUE_F, BLUE_S, 11, "700", "1.3")
    for k in range(3):
        for j in range(4):
            g += cell(BX + j * (CA + GAP), top + k * (CH + GAP), CA, CH, str(B[e][k][j]),
                      BLUE_F, BLUE_S, 11, "700", "1.3")
    for i in range(2):
        for j in range(4):
            g += cell(ZX + j * (CZ + GAP), a_top + i * (CH + GAP), CZ, CH, str(Z[e][i][j]),
                      GRN_F, GRN, 11, "700", "1.5")
    g += [mono(AX + AW + OPW / 2.0, mid + 5, "@", 14, INK, "middle", "700"),
          mono(BX + BW + OPW / 2.0, mid + 5, "=", 14, INK, "middle", "700")]
    g += cell(PILL_X - 36, mid - 11, 72, 22, "entry %d" % e, AMBER_F, AMBER_S, 9.5, "700", "1.5")
    g.append(mono(PILL_X, mid + 27, "Chapter 10's numbers" if e == 0 else "new numbers",
                  8, MUTE, "middle"))

# the wall between the entries
DIV_Y = (BAND_TOP[0] + block_h(3) + BAND_TOP[1] - 19) / 2.0
WALL = "no term ever reads across entries"
g.append('  <line x1="32" y1="%s" x2="688" y2="%s" stroke="%s" stroke-width="1.2" '
         'stroke-dasharray="5 4"/>' % (DIV_Y, DIV_Y, RED_S))
g.append('  <rect x="%s" y="%s" width="%s" height="16" fill="%s"/>'
         % (360 - len(WALL) * 5.1 / 2.0 - 10, DIV_Y - 8, len(WALL) * 5.1 + 20, BG))
g.append(mono(360, DIV_Y + 3, WALL, 8.5, RED_S, "middle", "600"))

g.append(mono(360, H - 36, subscript("Z[b, i, j] = &#931;", "k",
                                     " A[b, i, k] &#183; B[b, k, j]   &#8212;   b only says which problem"),
              9, MUTE, "middle"))
g.append(mono(360, H - 18, "Z[b] = A[b] @ B[b]: one ordinary matmul per entry, "
                           "and entry 1 changed nothing in entry 0", 9.5, GRN, "middle", "700"))
g.append("</svg>")
write("matmul-per-entry.svg", NL.join(g) + NL,
      "%s @ %s -> %s, entry 0 = %s" % (shp(shape_of(A)), shp(shape_of(B)), shp(shape_of(Z)), Z[0]))

# ══════════════ FIGURE B — swap-last-two.svg ══════════════
SW_, SH_, SG_ = 18, 15, 3                   # small blank cells: width, height, gap
ENTRY_F = [(BLUE_F, BLUE_S), (AMBER_F, AMBER_S)]


def slab_size(rows, cols):
    return cols * SW_ + (cols - 1) * SG_, rows * SH_ + (rows - 1) * SG_


def slabs(cx, top, shape, data, labels, label_cols):
    """One small grid per index of axis 0, side by side, each cell coloured by the
    entry of B it came from (read off the permuted tags, not assumed)."""
    n, rows, cols = shape
    w, h = slab_size(rows, cols)
    gap = 30 if n == 2 else 12
    x0 = cx - (n * w + (n - 1) * gap) / 2.0
    out = []
    for s in range(n):
        x = x0 + s * (w + gap)
        out.append(mono(x + w / 2.0, top - 7, labels[s], 8.5, label_cols[s], "middle", "700"))
        for r in range(rows):
            for c in range(cols):
                entry = data[(s * rows + r) * cols + c][0]
                out.append(box(x + c * (SW_ + SG_), top + r * (SH_ + SG_), SW_, SH_,
                               ENTRY_F[entry][0], ENTRY_F[entry][1]))
        out.append(mono(x + w / 2.0, top + h + 13, "%d &#215; %d" % (rows, cols), 8, MUTE, "middle"))
    return out


H = 510
LCX, RCX = 180, 540                         # centres of the wrong and right halves
g = head(H)
g.insert(1, '  <defs>%s%s</defs>' % (marker("bad", RED_S), marker("ok", GRN)))
g += [mono(360, 26, "for a stack, B%s means: swap the last two axes" % SUP_T, 11, MUTE, "middle", "600"),
      mono(360, 44, "the backward pass needs dA[b] = dZ[b] @ B[b]%s: each entry's own matrix, transposed"
           % SUP_T, 8.5, MUTE, "middle")]

g += [mono(360, 70, "B  %s" % span(shp(B_TEST), BLUE_S), 10, MUTE, "middle", "700"),
      mono(360, 84, shp(AXES), 8, MUTE, "middle")]
g += slabs(360, 110, B_TEST, TAGS, ["entry 0", "entry 1"], [BLUE_S, AMBER_S])

g.append(arrow(316, 200, 216, 238, RED_S, "bad"))
g.append(arrow(404, 200, 504, 238, GRN, "ok"))
g.append('  <line x1="360" y1="244" x2="360" y2="450" stroke="%s" stroke-width="1.5"/>' % DIVIDER)

# left: reverse every axis
g += [mono(LCX, 256, "transpose(B) &#8212; reverse all axes", 9.5, RED_S, "middle", "700"),
      mono(LCX, 274, shp(WRONG_SHAPE), 11, RED_S, "middle", "700"),
      mono(LCX + 44, 275, "&#10007;", 14, RED_S, "middle", "700"),
      mono(LCX, 288, shp(WRONG_AXES), 8, MUTE, "middle")]
g += slabs(LCX, 312, WRONG_SHAPE, WRONG, ["[%d]" % s for s in range(WRONG_SHAPE[0])],
           [MUTE] * WRONG_SHAPE[0])
g += [mono(LCX, 432, "the batch axis has moved to the end: meaningless", 8.5, RED_S, "middle", "700"),
      mono(LCX, 446, "every matrix now holds a column from each entry", 8, MUTE, "middle")]

# right: swap only the last two
g += [mono(RCX, 256, "transpose(B, %s) &#8212; swap the last two" % shp(SWAP), 9.5, GRN, "middle", "700"),
      mono(RCX, 274, shp(RIGHT_SHAPE), 11, GRN, "middle", "700"),
      mono(RCX + 44, 275, "&#10003;", 14, GRN, "middle", "700"),
      mono(RCX, 288, shp(RIGHT_AXES), 8, MUTE, "middle")]
g += slabs(RCX, 312, RIGHT_SHAPE, RIGHT, ["entry 0", "entry 1"], [BLUE_S, AMBER_S])
g += [mono(RCX, 432, "each %d &#215; %d matrix becomes %d &#215; %d" % (B_TEST[1], B_TEST[2], RIGHT_SHAPE[1],
                                                                       RIGHT_SHAPE[2]),
           8.5, GRN, "middle", "700"),
      mono(RCX, 446, "and each one still belongs to a single entry", 8, MUTE, "middle")]

g.append(mono(360, H - 34, "dA = dZ @ B%s with dZ %s:  dZ @ %s  &#8594;  %s"
              % (SUP_T, shp(Z_TEST), shp(WRONG_SHAPE), span(ERR_WRONG, RED_S)), 9, MUTE, "middle"))
g.append(mono(360, H - 16, "with uneven sizes the mistake is loud; with equal sizes it can pass silently",
              9.5, GRN, "middle", "700"))
g.append("</svg>")
write("swap-last-two.svg", NL.join(g) + NL,
      "%s -> reverse %s, swap-last-two %s; wrong path: %s"
      % (shp(B_TEST), shp(WRONG_SHAPE), shp(RIGHT_SHAPE), ERR_WRONG))

# ══════════════ FIGURE C — shared-weight-sum.svg (animated) ══════════════
# Same SMIL frame cycling as scatter-add.svg: one <g> per frame, opacity stepped.
CH3, G3 = 28, 4
ATW, DZW, CTW, WGW = 26, 22, 28, 44         # cell widths: A^T, dZ, contribution, W.grad


def width3(cols, cw):
    return cols * cw + (cols - 1) * G3


ATX = 30
DZX = ATX + width3(2, ATW) + 32
CTX = DZX + width3(4, DZW) + 32
WGX = CTX + width3(4, CTW) + 78
TOP3 = 114
ROWS3_H = 3 * CH3 + 2 * G3
MID3 = TOP3 + ROWS3_H / 2.0
DZ_TOP = MID3 - (2 * CH3 + G3) / 2.0
PANEL_CX = (ATX + CTX + width3(4, CTW)) / 2.0
WG_CX = WGX + width3(4, WGW) / 2.0

N = len(SNAPS)
FRAMES = []
DUR = 3.0 * N
keyTimes = ";".join("%.4f" % (j / float(N)) for j in range(N + 1))
H = 292
g = head(H)
g.insert(1, '  <defs>%s%s</defs>' % (marker("addr", RED_S), marker("addg", GREY_S)))
g += [mono(360, 26, "one W shared by every entry: its gradient is the SUM over the entries",
           11, MUTE, "middle", "600"),
      mono(360, 44, "Z = A @ W with A %s and one shared W %s (Chapter 10's B); L = sum(Z), so dZ is all ones"
           % (shp(shape_of(A)), shp(shape_of(W))), 8.5, MUTE, "middle")]

for f, (entry, snap) in enumerate(SNAPS):
    vals = ";".join("1" if j == f else "0" for j in range(N)) + ";" + ("1" if f == 0 else "0")
    fg = ['<g opacity="%d">' % (1 if f == 0 else 0),
          '  <animate attributeName="opacity" values="%s" keyTimes="%s" calcMode="discrete" '
          'dur="%ss" repeatCount="indefinite"/>' % (vals, keyTimes, DUR)]
    live = entry is not None
    who = "b" if not live else str(entry)
    if not live:
        fg.append(mono(360, 72, "before backward &#8212; W.grad is all zeros", 10.5, "#5a4220", "middle", "700"))
    elif entry == 0:
        fg.append(mono(360, 72, "entry 0 adds A[0]%s @ dZ[0] into W.grad" % SUP_T, 10.5, RED_S, "middle", "700"))
    else:
        fg.append(mono(360, 72, "entry 1 adds A[1]%s @ dZ[1] on top of it" % SUP_T, 10.5, RED_S, "middle", "700"))

    lab = MUTE if live else FAINT
    fg += [mono(ATX + width3(2, ATW) / 2.0, TOP3 - 10, "A[%s]%s  %s" % (who, SUP_T, shp([3, 2])),
                9, lab, "middle", "600"),
           mono(DZX + width3(4, DZW) / 2.0, TOP3 - 10, "dZ[%s]  %s" % (who, shp([2, 4])), 9, lab, "middle", "600"),
           mono(CTX + width3(4, CTW) / 2.0, TOP3 - 10, "contribution  %s" % shp([3, 4]),
                9, lab, "middle", "600"),
           mono(WG_CX, TOP3 - 10, "W.grad  %s" % span(shp(shape_of(W)), RED_S if live else FAINT),
                9.5, MUTE, "middle", "700")]

    # the side panel: this entry's contribution, computed in front of the reader
    for k in range(3):
        for i in range(2):
            x, y = ATX + i * (ATW + G3), TOP3 + k * (CH3 + G3)
            fg += (cell(x, y, ATW, CH3, str(AT[entry][k][i]), BLUE_F, BLUE_S, 11, "700", "1.3") if live
                   else [box(x, y, ATW, CH3, GREY_F, GREY_S, "1.1")])
    for i in range(2):
        for j in range(4):
            x, y = DZX + j * (DZW + G3), DZ_TOP + i * (CH3 + G3)
            fg += (cell(x, y, DZW, CH3, str(DZ[entry][i][j]), BLUE_F, BLUE_S, 11, "700", "1.3") if live
                   else [box(x, y, DZW, CH3, GREY_F, GREY_S, "1.1")])
    for k in range(3):
        for j in range(4):
            x, y = CTX + j * (CTW + G3), TOP3 + k * (CH3 + G3)
            fg += (cell(x, y, CTW, CH3, str(CONTRIB[entry][k][j]), RED_F, RED_S, 11, "700", "1.6") if live
                   else [box(x, y, CTW, CH3, GREY_F, GREY_S, "1.1")])
    op = INK if live else FAINT
    fg += [mono(DZX - 16, MID3 + 5, "@", 14, op, "middle", "700"),
           mono(CTX - 16, MID3 + 5, "=", 14, op, "middle", "700")]
    ax1, ax2 = CTX + width3(4, CTW) + 12, WGX - 14
    fg.append(arrow(ax1, MID3, ax2, MID3, RED_S if live else GREY_S, "addr" if live else "addg", "1.8"))
    fg.append(mono((ax1 + ax2) / 2.0, MID3 - 8, "+=", 11, RED_S if live else FAINT, "middle", "700"))

    # W.grad itself
    before = SNAPS[f - 1][1] if live else None
    for k in range(3):
        y = TOP3 + k * (CH3 + G3)
        for j in range(4):
            fg += cell(WGX + j * (WGW + G3), y, WGW, CH3, str(snap[k][j]),
                       RED_F if live else GREY_F, RED_S if live else GREY_S,
                       11, "700" if live else "400", "2" if live else "1.2", INK if live else FAINT)
        if live:
            fg.append(mono(WGX + width3(4, WGW) + 10, y + CH3 / 2.0 + 4, "&#8592; %d + %d"
                           % (before[k][0], CONTRIB[entry][k][0]), 8.5, RED_S, "start", "700"))

    if live:
        row0 = AT[entry][0]
        fg.append(mono(PANEL_CX, TOP3 + ROWS3_H + 22,
                       "dZ is all ones, so each row is a row sum of A[%d]%s:  %d + %d = %d"
                       % (entry, SUP_T, row0[0], row0[1], CONTRIB[entry][0][0]), 8.5, MUTE, "middle"))
        fg.append(mono(WG_CX, TOP3 + ROWS3_H + 22,
                       "0 + entry 0" if entry == 0 else "entry 0 + entry 1", 8.5, RED_S, "middle", "700"))
    else:
        fg.append(mono(PANEL_CX, TOP3 + ROWS3_H + 22,
                       "each entry b will hand W its own A[b]%s @ dZ[b]" % SUP_T, 8.5, FAINT, "middle"))
        fg.append(mono(WG_CX, TOP3 + ROWS3_H + 22, "one [3, 4] slot for both", 8.5, FAINT, "middle"))
    fg.append("</g>")
    FRAMES.append(NL.join(fg))

g += FRAMES
g.append(mono(360, H - 34, subscript("W is used once per entry, so its gradient is the sum over entries:  &#931;",
                                     "b", " A[b]%s @ dZ[b]" % SUP_T), 9, MUTE, "middle"))
g.append(mono(360, H - 16, "the scatter-add rule again: a tensor used twice gets both gradients ADDED",
              9.5, GRN, "middle", "700"))
g.append("</svg>")
write("shared-weight-sum.svg", NL.join(g) + NL,
      "%d animated frames, W.grad rows %s" % (N, [row[0] for row in W_GRAD]))

print(NL + "Z[0] = %s   Z[1] = %s   (per-entry matmul == 3-D rule, computed)" % (Z[0], Z[1]))
print("transpose(B) %s -> %s   transpose(B, %s) -> %s" % (shp(B_TEST), shp(WRONG_SHAPE), shp(SWAP),
                                                         shp(RIGHT_SHAPE)))
print("contributions %s + %s = W.grad %s   (checked by flattening A and by nudging W)"
      % ([r[0] for r in CONTRIB[0]], [r[0] for r in CONTRIB[1]], [r[0] for r in W_GRAD]))
