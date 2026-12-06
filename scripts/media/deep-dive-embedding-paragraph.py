"""
Deep dive — Training an embedding table on a paragraph: all three figures.

Teaches:
  paragraph-frequency.svg  why the naive run is blurry: one word, "the", is a
                           quarter of the corpus and sits in every window.
  paragraph-training.svg   both runs falling away from the uniform-guess line.
                           The two curves are NOT comparable to each other:
                           they are scored on different sets of pairs.
  paragraph-map.svg        the finished table flattened to two dimensions by
                           PCA, with the animals and the vehicles landing in
                           different places.

Output:
  docs/assets/deep-dives/paragraph-frequency.svg
  docs/assets/deep-dives/paragraph-training.svg
  docs/assets/deep-dives/paragraph-map.svg

Every number drawn comes from docs/assets/deep-dives/ch-18-paragraph-run.json,
which is written by the exercise itself:

    bun run exercises/deep-dive-embedding-paragraph.ts
    python scripts/media/deep-dive-embedding-paragraph.py
"""
import io
import json
import math
import os
import sys
import xml.dom.minidom as minidom

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
NL = chr(10)
OUT = "docs/assets/deep-dives/"
RUN = OUT + "ch-18-paragraph-run.json"
os.makedirs(OUT, exist_ok=True)

BG, INK, MUTE = "#faf7f0", "#2c2416", "#8b7355"
BLUE_F, BLUE_S = "#dde8f0", "#1e6091"
RED_F, RED_S = "#f3e6e4", "#a94442"
AMBER_F, AMBER_S = "#fef3c7", "#b45309"
GREY_S = "#c9bfa8"
GRN = "#2e7d32"

if not os.path.exists(RUN):
    sys.exit("run the exercise first: bun run exercises/deep-dive-embedding-paragraph.ts")
D = json.load(io.open(RUN, encoding="utf-8"))

ANIMALS = ["dog", "cat", "bird"]
VEHICLES = ["car", "bus", "train"]


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def mono(x, y, t, size=10, fill=INK, anchor="start", weight="400"):
    return ('  <text x="%.1f" y="%.1f" text-anchor="%s" font-family="monospace" font-size="%s" '
            'font-weight="%s" fill="%s">%s</text>' % (x, y, anchor, size, weight, fill, t))


def write(name, body, note):
    open(OUT + name, "w", encoding="utf-8").write(body)
    minidom.parse(OUT + name)
    print("%-28s %s" % (name, note))


# ═════════════ FIGURE 1 — paragraph-frequency.svg ═════════════
TOP = D["topWords"][:8]
biggest = TOP[0][1]
total = D["wordCount"]
BX, BY, BW, BH, BG_ = 150, 78, 420, 20, 8

g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 320" width="720" height="320">',
     '  <rect width="720" height="320" fill="%s" rx="12"/>' % BG,
     mono(360, 26, "one word is a quarter of the corpus", 11, MUTE, "middle", "600"),
     mono(360, 44, "%d words, %d distinct &#8212; how often the commonest ones appear"
          % (total, D["vocabSize"]), 8.5, MUTE, "middle")]
for i, (word, count) in enumerate(TOP):
    y = BY + i * (BH + BG_)
    w = count / biggest * BW
    hot = i == 0
    g.append(mono(BX - 10, y + 14, esc(word), 10.5, INK if hot else MUTE, "end", "700" if hot else "400"))
    g.append('  <rect x="%s" y="%s" width="%.1f" height="%s" rx="3" fill="%s" stroke="%s" '
             'stroke-width="%s"/>' % (BX, y, max(w, 2), BH, RED_F if hot else BLUE_F,
                                      RED_S if hot else BLUE_S, "1.8" if hot else "1.1"))
    g.append(mono(BX + max(w, 2) + 8, y + 14, str(count), 9.5,
                  RED_S if hot else MUTE, "start", "700" if hot else "400"))
    if hot:
        g.append(mono(BX + w / 2, y + 14, "%.0f%% of every word in the paragraph"
                      % (count * 100.0 / total), 9, "#fff", "middle", "700"))
g.append(mono(360, 268, "every two-word window contains it, so it says nothing about WHICH "
              "word is at the centre", 9, MUTE, "middle"))
# Derived, not asserted: the pairs run B loses are exactly the pairs with "the" on one side.
g.append(mono(360, 288, "&#8212; and it sits on one side of %d of the %d training pairs"
              % (D["runA"]["pairs"] - D["runB"]["pairs"], D["runA"]["pairs"]), 9, RED_S, "middle", "700"))
g.append(mono(360, 308, "run B simply refuses to train on it", 9, GRN, "middle", "700"))
g.append("</svg>")
write("paragraph-frequency.svg", NL.join(g) + NL,
      '"%s" = %d of %d words' % (TOP[0][0], TOP[0][1], total))

# ═════════════ FIGURE 2 — paragraph-training.svg ═════════════
LA, LB = D["runA"]["losses"], D["runB"]["losses"]
steps = len(LA)
uniform = D["uniformLoss"]
lo = min(min(LA), min(LB)) - 0.15
hi = max(uniform, max(LA[0], LB[0])) + 0.15
PX, PY, PW, PH = 78, 84, 560, 180
sx = lambda s: PX + s / (steps - 1) * PW
sy = lambda v: PY + PH - (v - lo) / (hi - lo) * PH

g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 340" width="720" height="340">',
     '  <rect width="720" height="340" fill="%s" rx="12"/>' % BG,
     mono(360, 26, "both runs fall away from the uniform-guess line", 11, MUTE, "middle", "600"),
     mono(360, 44, "cross-entropy over %d steps, full batch" % steps, 8.5, MUTE, "middle")]
# axes
g.append('  <line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="1.2"/>'
         % (PX, PY, PX, PY + PH, GREY_S))
g.append('  <line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="1.2"/>'
         % (PX, PY + PH, PX + PW, PY + PH, GREY_S))
for v in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]:
    if lo <= v <= hi:
        g.append(mono(PX - 8, sy(v) + 4, "%.1f" % v, 8, MUTE, "end"))
        g.append('  <line x1="%s" y1="%.1f" x2="%s" y2="%.1f" stroke="#efe9dc" stroke-width="0.8"/>'
                 % (PX, sy(v), PX + PW, sy(v)))
for s in [0, steps // 4, steps // 2, 3 * steps // 4, steps - 1]:
    g.append(mono(sx(s), PY + PH + 16, str(s + 1), 8, MUTE, "middle"))
g.append(mono(PX + PW / 2, PY + PH + 34, "training step", 8.5, MUTE, "middle"))

# the "knows nothing" line
g.append('  <line x1="%s" y1="%.1f" x2="%s" y2="%.1f" stroke="%s" stroke-width="1.4" '
         'stroke-dasharray="5 4"/>' % (PX, sy(uniform), PX + PW, sy(uniform), AMBER_S))
g.append(mono(PX + PW - 4, sy(uniform) - 7, "ln(%d) = %.3f  &#8212;  a uniform guess"
              % (D["vocabSize"], uniform), 8.5, AMBER_S, "end", "700"))

for losses, colour, label in ((LA, BLUE_S, "A: every word"), (LB, RED_S, "B: \"the\" dropped")):
    pts = " ".join("%.1f,%.1f" % (sx(i), sy(v)) for i, v in enumerate(losses))
    g.append('  <polyline points="%s" fill="none" stroke="%s" stroke-width="1.8"/>' % (pts, colour))
    g.append(mono(PX + PW + 6, sy(losses[-1]) + 4, "%.3f" % losses[-1], 9, colour, "start", "700"))

LEG = PY + PH + 52
for i, (colour, label, pairs) in enumerate(
        ((BLUE_S, "A: every word", D["runA"]["pairs"]), (RED_S, 'B: "the" dropped', D["runB"]["pairs"]))):
    x = 150 + i * 260
    g.append('  <line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="2.4"/>'
             % (x, LEG, x + 26, LEG, colour))
    g.append(mono(x + 34, LEG + 4, "%s   %d pairs" % (label, pairs), 9, INK, "start", "600"))
g.append(mono(360, 326, "the two curves are NOT comparable &#8212; B is scored on a different, smaller set of pairs", 8.5, MUTE, "middle"))
g.append("</svg>")
write("paragraph-training.svg", NL.join(g) + NL,
      "A %.3f -> %.3f,  B %.3f -> %.3f" % (LA[0], LA[-1], LB[0], LB[-1]))

# ═════════════ FIGURE 3 — paragraph-map.svg ═════════════
pts = D["points"]
xs = [p["xy"][0] for p in pts]
ys = [p["xy"][1] for p in pts]
MX, MY, MW, MH = 60, 84, 600, 300
pad = 0.08
xlo, xhi = min(xs), max(xs)
ylo, yhi = min(ys), max(ys)
xr, yr = (xhi - xlo) or 1, (yhi - ylo) or 1
px = lambda v: MX + ((v - xlo) / xr * (1 - 2 * pad) + pad) * MW
py = lambda v: MY + MH - ((v - ylo) / yr * (1 - 2 * pad) + pad) * MH

g = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 430" width="720" height="430">',
     '  <rect width="720" height="430" fill="%s" rx="12"/>' % BG,
     mono(360, 26, "the finished table, flattened to two dimensions", 11, MUTE, "middle", "600"),
     mono(360, 44, "all %d words placed by PCA. nothing labelled them &#8212; the only training "
          "signal was which words sit near which" % len(pts), 8.5, MUTE, "middle")]

for p in pts:
    word, (x, y) = p["word"], p["xy"]
    if word in ANIMALS:
        fill, stroke, r = "#e8f0e4", GRN, 5.5
    elif word in VEHICLES:
        fill, stroke, r = RED_F, RED_S, 5.5
    else:
        fill, stroke, r = "none", GREY_S, 2.4
    g.append('  <circle cx="%.1f" cy="%.1f" r="%s" fill="%s" stroke="%s" stroke-width="%s"/>'
             % (px(x), py(y), r, fill, stroke, "1.8" if r > 3 else "1"))

for p in pts:
    word, (x, y) = p["word"], p["xy"]
    if word in ANIMALS or word in VEHICLES:
        g.append(mono(px(x), py(y) - 10, esc(word), 10.5,
                      GRN if word in ANIMALS else RED_S, "middle", "700"))

gapB = D["runB"]["gap"]
g.append(mono(70, 404, "&#9679; animals", 9.5, GRN, "start", "700"))
g.append(mono(168, 404, "&#9679; vehicles", 9.5, RED_S, "start", "700"))
g.append(mono(276, 404, "&#9679; the other %d words" % (len(pts) - 6), 9.5, MUTE))
g.append(mono(650, 404, "within &#8722; across = %.2f" % gapB, 9.5, INK, "end", "700"))
g.append("</svg>")
write("paragraph-map.svg", NL.join(g) + NL,
      "%d words projected, gap %.2f" % (len(pts), gapB))
