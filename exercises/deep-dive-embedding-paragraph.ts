/**
 * GUIDED LAB — Training an embedding table on a paragraph
 * ═══════════════════════════════════════════════════════
 * Part 4 of 6: Language Model Inputs (extends Chapter 18)
 *
 * WHAT WE'RE BUILDING:  a small full-softmax skip-gram run — 240 words, 87
 *                       distinct, an Embedding + Linear output head trained
 *                       to predict context words, then read back out.
 * WHY IT MATTERS:       This turns Ch 18's lookup and scatter-add backward
 *                       pass into one complete learning program. The corpus
 *                       is deliberately small and controlled, so we can
 *                       inspect the mechanism rather than make a research
 *                       claim from its results.
 * WHAT THIS UNLOCKS:    → Chapter 19 (Positional Encoding) — the same
 *                       Embedding, about to gain a "where" signal on top of
 *                       the "what" this file measures.
 *
 * REFERENCE: docs/deep-dives/ch-18-embeddings-on-a-paragraph.md
 *
 * ──────────────────────────────────────────────────────────────────────────
 * WHY THIS FILE EXISTS
 * ──────────────────────────────────────────────────────────────────────────
 * NOTHING NEW IS IMPORTED. Embedding (Ch 18), Linear (Ch 13),
 * crossEntropyFromLogits (Ch 12), Adam (Ch 14). If this file runs, you have
 * correctly assembled pieces you already built into something nobody handed
 * you the wiring for.
 *
 * Work in this order:
 *   1. buildPairs   — first verify its five-word worked example (8 pairs).
 *   2. train        — wire together the familiar five-line training loop.
 *   3. makeReader   — inspect rows with cosine, not a single lucky neighbour.
 *   4. PCA helpers  — OPTIONAL visualization after the core lab works.
 *
 * What IS new: turning a paragraph into (centre, context) training pairs —
 * Chapter 18 never needed a window — then reading a trained table back out.
 *
 * ──────────────────────────────────────────────────────────────────────────
 * THE RUNNING EXAMPLE — used in every trace below
 * ──────────────────────────────────────────────────────────────────────────
 * A 240-word paragraph about animals in a garden and vehicles on a road,
 * written for this deep dive:
 *
 *     240 words, 87 distinct
 *     "the" occurs 63 times — 26% of every word in the paragraph
 *     skip-gram window ±2, vocabulary treated as WORDS, not BPE subwords
 *
 * The training task is word2vec's skip-gram objective: for each word,
 * predict the words that surround it. No labels, no categories, no
 * similarity term anywhere in the loss.
 *
 * ──────────────────────────────────────────────────────────────────────────
 * WHAT A CORRECT IMPLEMENTATION PRODUCES
 * ──────────────────────────────────────────────────────────────────────────
 * NOTHING HERE IS SEEDED — `randn` draws fresh numbers every run — so expect
 * real scatter. These are ranges measured over eight separate runs, not one
 * number to match exactly:
 *
 *                          run A: every word     run B: "the" dropped
 *     training pairs             954                    480
 *     loss: starts at        ln(87) = 4.4659       ln(87) = 4.4659
 *     loss: ends near           2.3 – 2.4              1.7 – 1.9
 *     within-group cosine      0.35 – 0.55            0.25 – 0.45
 *     across-group cosine      0.07 – 0.25          −0.04 – 0.11
 *     GAP (within − across)    0.2  – 0.4             0.2  – 0.43
 *
 * The individual within/across numbers move a lot between runs, and
 * `within` in particular has real scatter — do not treat these as tight
 * bands. `across` can even go slightly negative in run B. The GAP moves the
 * least of any of these. If your two gaps both land somewhere around
 * 0.2–0.4, and "across" in run B is noticeably closer to zero than in run
 * A, you have it right. If either loss never drops below ln(87), a
 * parameter from one of the two layers is not reaching the optimizer.
 *
 * ──────────────────────────────────────────────────────────────────────────
 * WHAT IS GIVEN, AND WHY
 * ──────────────────────────────────────────────────────────────────────────
 * tokenize() and report() are written for you. tokenize() is regex and Map
 * bookkeeping — lowercasing, splitting on runs of letters, counting
 * frequencies — and teaches nothing about embeddings that Chapter 16's
 * buildVocab did not already teach. report() is console.log formatting.
 * Neither is the point of this exercise.
 *
 * Everything else is yours.
 */
import { Embedding } from "../src/nn/embedding.ts";
import { Linear } from "../src/nn/linear.ts";
import { crossEntropyFromLogits } from "../src/nn/losses.ts";
import { Adam } from "../src/optim/adam.ts";
import { createTensor } from "../src/tensor/types.ts";

// Written for this deep dive. Two families of things — animals and vehicles
// — each with their own verbs, plus shared scenery (garden, road, river)
// that both touch. Nothing in the text marks which word belongs to which
// family.
const PARAGRAPH = `
The dog sleeps in the garden every afternoon. The cat sleeps on the warm wall
beside it. A bird sleeps in the tall tree above them both. In the morning the
dog runs across the field, and the cat runs along the fence, while the bird
flies over the river. The dog eats bread from the table. The cat eats fish
from a bowl. The bird eats seeds from the ground. At night the dog is quiet,
the cat is quiet, and the bird is quiet too.

The red car drives along the road past the garden. A blue bus drives through
the town every hour. The old train drives beside the river and over the
bridge. The car carries two people to the city. The bus carries many people
to the town. The train carries goods to the harbour. The car is fast, the bus
is slow, and the train is very fast. The driver stops the car near the wall.
The driver stops the bus near the tree. The driver stops the train near the
bridge.

The child watches the dog and the cat from the window. The child watches the
car and the bus from the door. The child likes the bird and the train best of
all, because the bird sings and the train sounds like thunder. Every evening
the child walks home along the road, past the garden, over the bridge, and
beside the river.
`;

const WINDOW = 2;          // how far either side counts as "context"
const D_MODEL = 16;        // numbers per word
const STEPS = 600;
const LEARNING_RATE = 0.05;
const CUTOFF = 12;         // run B drops any word occurring this often or more
const SHOW_FREQUENCY_EXTENSION = false; // optional: compare against a run without "the"
const SHOW_PCA = false;    // optional Stage 4; also regenerates the docs JSON
const ANIMALS = ["dog", "cat", "bird"];
const VEHICLES = ["car", "bus", "train"];

/** A tokenized corpus: the word list, the sorted vocabulary, and lookups. */
interface Corpus {
  words: string[];
  vocab: string[];
  stoi: Map<string, number>;
  counts: Map<string, number>;
}

/** The toolkit `makeReader` hands back for reading a trained table. */
interface Reader {
  row(i: number): number[];
  rowOf(word: string): number[];
  nearest(word: string, k?: number): Array<[string, number]>;
  meanPair(a: string[], b: string[]): number;
  within: number;
  across: number;
  gap: number;
}

// ═══ GIVEN — plumbing, not learning ═════════════════════════════════════════

/** Lowercase, split into words, and count how often each one occurs. */
function tokenize(text: string): Corpus {
  const words = text.toLowerCase().match(/[a-z]+/g) ?? [];
  const vocab = [...new Set(words)].sort();
  const stoi = new Map(vocab.map((w, i) => [w, i]));
  const counts = new Map<string, number>();
  for (const word of words) counts.set(word, (counts.get(word) ?? 0) + 1);
  return { words, vocab, stoi, counts };
}

/** Print one run's headline numbers and its neighbour lists. */
function report(label: string, pairs: number, losses: number[], uniformLoss: number, reader: Reader): void {
  console.log(`\n─── ${label} ───`);
  console.log(`  ${pairs} training pairs, final loss ${losses[losses.length - 1]!.toFixed(4)}` +
    `   (a uniform guess scores ln(V) = ${uniformLoss.toFixed(4)})`);
  for (const word of [...ANIMALS, ...VEHICLES]) {
    console.log(`    ${word.padEnd(6)} ->  ${reader.nearest(word, 3)
      .map(([w, s]) => `${w} ${s.toFixed(2)}`).join("   ")}`);
  }
  console.log(`  within (animals+vehicles avg)  ${reader.within.toFixed(4)}`);
  console.log(`  across (animals vs vehicles)   ${reader.across.toFixed(4)}`);
  console.log(`  GAP                            ${reader.gap.toFixed(4)}`);
}

// ═══ YOURS — everything below ═══════════════════════════════════════════════

/**
 * Build skip-gram training pairs: for every word, pair it with each word
 * within `window` positions on either side. Skip any pair where EITHER word
 * occurs `keepBelow` times or more — see "why keepBelow exists" below.
 *
 * ── A WORKED EXAMPLE, SMALL ENOUGH TO SEE ──────────────────────────────────
 * Five words, window = 1:
 *
 *     position   0    1    2    3    4
 *     word       a    b    c    b    a
 *
 * At position 0 ("a") the only neighbour within 1 step is position 1 ("b") —
 * position −1 does not exist. At position 2 ("c") both neighbours exist:
 * position 1 ("b") and position 3 ("b"). Walking every position:
 *
 *     centre "a" (pos 0)  ->  context "b" (pos 1)
 *     centre "b" (pos 1)  ->  context "a" (pos 0), context "c" (pos 2)
 *     centre "c" (pos 2)  ->  context "b" (pos 1), context "b" (pos 3)
 *     centre "b" (pos 3)  ->  context "c" (pos 2), context "a" (pos 4)
 *     centre "a" (pos 4)  ->  context "b" (pos 3)
 *
 *     8 pairs total: (a,b) (b,a) (b,c) (c,b) (c,b) (b,c) (b,a) (a,b)
 *
 * ── THE RULE, LIFTED OUT OF THAT ───────────────────────────────────────────
 *     for each position i in the corpus
 *         for each offset from -window to +window, skipping 0
 *             j = i + offset
 *             if j is out of range, skip it — do NOT wrap around
 *             record (word at i, word at j) as one training pair, as IDS
 *
 * ── WHY keepBelow EXISTS ────────────────────────────────────────────────────
 * "the" occurs 63 times in this 240-word paragraph — 26% of every word. It
 * sits in nearly every window, so it is a context for almost every centre
 * word, and predicting it correctly is easy and says nothing about which
 * word is at the centre. `keepBelow` lets a caller say "skip any position —
 * as centre OR as context — whose word occurs this many times or more."
 * Passing `Infinity` keeps everything.
 *
 * ── PITFALL: checking BOTH sides of the pair ───────────────────────────────
 * A pair must be dropped if EITHER the centre word or the context word is
 * too frequent. Checking only the centre still lets "the" flood every other
 * word's context list.
 *
 * REQUIRED CHECKPOINTS:
 *   tokenize("a b c b a"), window=1, keepBelow=Infinity → 8 pairs exactly.
 *   Real paragraph, window=2, keepBelow=Infinity          → 954 pairs.
 *   Real paragraph, window=2, keepBelow=12                → 480 pairs.
 */
// ─── STAGE 1 — pairs: prove the data is right before training ───────────────

function buildPairs(corpus: Corpus, window: number, keepBelow: number):
  { centres: number[]; contexts: number[] } {
  throw new Error("Not implemented — read the deep dive doc first");
}

/**
 * Train Embedding(vocabSize, dModel) + Linear(dModel, vocabSize) to predict
 * the context word from the centre word, for `steps` full-batch steps.
 * Returns the trained embedding and the loss recorded at every step.
 *
 * ── THE FIVE LINES — unchanged since Chapter 15 ─────────────────────────────
 *
 *     optimizer.zeroGrad();                                       // 1. forget
 *     const logits = head.forward(embedding.forward(centreIds));  // 2. guess
 *     const loss = crossEntropyFromLogits(logits, targets);       // 3. score
 *     loss.backward();                                            // 4. blame
 *     optimizer.step();                                           // 5. move
 *
 * What is new is not the loop. It is building the two tensors that loop
 * needs.
 *
 * ── centreIds: a FLAT list, not a [batch, seq] grid ─────────────────────────
 * Chapter 18's embedding always took a [batch, seq] tensor. Here there is no
 * sequence — each pair is independent — so centreIds is a plain [N] tensor,
 * one id per pair: `createTensor(centres, [N])`. `embedding.forward` handles
 * this fine, because `[...ids.shape, dModel]` works for any `ids.shape`,
 * including a 1-D one.
 *
 * ── targets: one-hot over the WHOLE VOCABULARY, not over ten classes ────────
 * A label tensor here is `[N, vocabSize]`, as wide as the vocabulary,
 * because the model is predicting which word — out of every word that
 * exists — sat next to the centre:
 *
 *     targetData[i * vocabSize + contexts[i]] = 1
 *
 * ── PITFALL: parameters from BOTH layers ────────────────────────────────────
 * The optimizer needs every trainable tensor, from the embedding table AND
 * the head: `[...embedding.parameters(), ...head.parameters()]`. Forgetting
 * the head's parameters means its weights never move — the loss will still
 * fall a little as the embedding compensates, but it will plateau far above
 * where it should.
 *
 * ── WHAT TO EXPECT ──────────────────────────────────────────────────────────
 * A uniform guess over V words scores `ln(V)`. On the real paragraph (V=87)
 * that is `ln(87) = 4.4659`. A correct implementation starts AT that line —
 * nothing has been learned yet — and falls under it within the first few
 * steps. If the loss never leaves `ln(V)`, a parameter is not reaching the
 * optimizer.
 */
// ─── STAGE 2 — training: make the two parameter sets learn ──────────────────

function train(centres: number[], contexts: number[], vocabSize: number,
                dModel: number, steps: number, learningRate: number):
  { embedding: Embedding; losses: number[] } {
  throw new Error("Not implemented — read the deep dive doc first");
}

/**
 * Build a small toolkit for reading a trained table: fetch a row, find a
 * word's nearest neighbours, and measure how close two GROUPS of words are
 * to each other on average.
 *
 * ── COSINE SIMILARITY, WORKED BY HAND ──────────────────────────────────────
 * `cos(a, b) = (a · b) / (|a| |b|)` — how aligned two vectors are, ignoring
 * their length. 1 means pointing the same way, 0 perpendicular, −1 opposite.
 *
 *     a = [1, 0]        b = [1, 1]
 *     a · b  =  1*1 + 0*1  =  1
 *     |a| = 1            |b| = sqrt(2) = 1.4142
 *     cos(a, b)  =  1 / (1 * 1.4142)  =  0.7071
 *
 * ── nearest(word, k): rank every OTHER word by cosine to this one's row ─────
 * Skip the word itself — cosine with itself is always 1 and tells you
 * nothing — sort the rest descending, keep the top k.
 *
 * ── meanPair(groupA, groupB): the average cosine across every cross pair ───
 * For "how close are animals to vehicles", average `cos(x, y)` over every x
 * in groupA and y in groupB, excluding any pair where `x === y` (matters
 * only when the two groups overlap).
 *
 * ── within / across / gap ───────────────────────────────────────────────────
 * `within` is the average of `meanPair(ANIMALS, ANIMALS)` and
 * `meanPair(VEHICLES, VEHICLES)` — how close each group is to ITSELF.
 * `across` is `meanPair(ANIMALS, VEHICLES)` — how close the two groups are
 * to EACH OTHER. The number worth reporting is `gap = within - across`.
 *
 * ── PITFALL: report the GAP, never a RATIO ─────────────────────────────────
 * `within / across` looks like the natural thing to report, and it is
 * wrong. Once frequent words are dropped, `across` can land near zero — and
 * a ratio with a near-zero denominator is not a measurement. Across eight
 * runs of this exact exercise, that ratio ranged from −24 to +12, while the
 * subtraction moved only from about 0.2 to 0.4. Subtract; do not divide.
 *
 * REQUIRED CHECKPOINT: before trusting the paragraph, verify by hand that
 * cos([1, 0], [1, 1]) ≈ 0.7071 and that nearest() never returns its own word.
 * Then use the ranges at the top of this file as noisy reference evidence,
 * not exact answers to match.
 */
// ─── STAGE 3 — reading: measure the table, not one lucky neighbour ─────────

function makeReader(embedding: Embedding, corpus: Corpus): Reader {
  throw new Error("Not implemented — read the deep dive doc first");
}

/**
 * Reduce many `dModel`-dimensional rows to the two directions along which
 * they vary the most, by power iteration — no libraries, about twenty
 * lines. Returns `[firstAxis, secondAxis]`, each a unit vector of length
 * `dModel`.
 *
 * ── THE IDEA ─────────────────────────────────────────────────────────────
 * This is optional because it is a visualization tool, not evidence that the
 * embeddings learned. PCA is defined on centred rows: calculate the mean row,
 * subtract it from every row, then multiply a random direction by the centred
 * data's covariance and renormalise. Repeating this converges on the direction
 * the data spreads out along the
 * most. That direction is the first principal axis.
 *
 * ── A WORKED EXAMPLE, SMALL ENOUGH TO SEE ──────────────────────────────────
 * Four points in 2D, already centred (mean `(0, 0)`):
 *
 *     (4, 1)   (-4, -1)   (1, -3)   (-1, 3)
 *
 * `covTimes(v)` means: for each row `r`, take how much of `r` points along
 * `v` (the dot product `r · v`), then add `r` scaled by that amount — i.e.
 * sum over every row `r` of `(r · v) * r`. Starting from `v = (1, 0)`:
 *
 *     row (4,1):    (4,1)·(1,0)  =  4    contributes   4 * (4,1)   = (16, 4)
 *     row (-4,-1):  (-4,-1)·(1,0) = -4   contributes  -4 * (-4,-1) = (16, 4)
 *     row (1,-3):   (1,-3)·(1,0) =  1    contributes   1 * (1,-3)  = (1, -3)
 *     row (-1,3):   (-1,3)·(1,0) = -1    contributes  -1 * (-1,3)  = (1, -3)
 *                                                       sum = (34, 2)
 *
 * Normalise `(34, 2)` to unit length — divide by `sqrt(34² + 2²) = 34.06` —
 * giving `(0.998, 0.059)`. Feed that back into `covTimes`, normalise again,
 * repeat. After enough rounds it settles at `(0.9903, 0.1387)` and stops
 * moving — that is the first axis.
 *
 * ── THE SECOND AXIS MUST BE KEPT PERPENDICULAR ─────────────────────────────
 * Run the same power iteration from a second starting guess, but after
 * every `covTimes()`, subtract off however much the result overlaps with
 * axis 1 (its dot product with axis 1, times axis 1) before renormalising.
 * Skipping this lets the second guess drift back onto the first axis, and
 * the two "different" axes end up identical.
 *
 *     overlap        =  covTimes(v) · axis1
 *     perpendicular  =  covTimes(v)  -  overlap * axis1
 *     axis2          =  perpendicular, normalised
 *
 * On the same four points this converges to `(-0.1387, 0.9903)` — check by
 * hand that `dot(axis1, axis2)` comes out at (very close to) zero.
 *
 * ── WHY ANY NONZERO STARTING GUESS WORKS ───────────────────────────────────
 * Power iteration converges from almost any start because `covTimes`
 * stretches the true axis direction more than any other, every round, so
 * any starting guess's component along the true axis comes to dominate. It
 * will not converge from a starting guess of exactly zero, and it converges
 * slowly from an unlucky one — 300 iterations is generous for this
 * exercise's table sizes.
 *
 * Verify: on the four points above, `(4, 1)` projects to `(4.100, 0.436)`
 * once the axes have converged — see `project` below.
 */
// ─── OPTIONAL STAGE 4 — PCA visualization ──────────────────────────────────

function principalAxes(rows: number[][], iterations: number): [number[], number[]] {
  throw new Error("Not implemented — read the deep dive doc first");
}

/**
 * Flatten one row to the two coordinates it would occupy on a PCA plot: how
 * far along `axis1`, and how far along `axis2`.
 *
 * ── THE RULE ────────────────────────────────────────────────────────────
 * Both are dot products — the projection of `row` onto each axis:
 *
 *     x = row · axis1        y = row · axis2
 *
 * Verify on `principalAxes`' own worked example: `(4, 1)` projects to
 * roughly `(4.100, 0.436)`.
 */
function project(row: number[], axis1: number[], axis2: number[]): [number, number] {
  throw new Error("Not implemented — read the deep dive doc first");
}

// ═══ RUN ════════════════════════════════════════════════════════════════════

try {
  const corpus = tokenize(PARAGRAPH);
  const byFrequency = [...corpus.counts.entries()].sort((a, b) => b[1] - a[1]);
  const V = corpus.vocab.length;
  const uniformLoss = Math.log(V);

  console.log("─── the corpus ───");
  console.log(`  ${corpus.words.length} words, ${V} distinct`);
  console.log(`  embedding table: ${V} x ${D_MODEL} = ${V * D_MODEL} learnable numbers`);
  const [topWord, topCount] = byFrequency[0]!;
  console.log(`  "${topWord}" alone is ${topCount} of ${corpus.words.length} words — ` +
    `${((topCount / corpus.words.length) * 100).toFixed(0)}% of the corpus`);

  // ── Run A: every word, including "the" ─────────────────────────────────
  const a = buildPairs(corpus, WINDOW, Infinity);
  const runA = train(a.centres, a.contexts, V, D_MODEL, STEPS, LEARNING_RATE);
  const readerA = makeReader(runA.embedding, corpus);
  report("A: train on every word", a.centres.length, runA.losses, uniformLoss, readerA);
  console.log("  Structure is there — animals sit closer to animals than to vehicles —");
  console.log("  but it is faint, and the top neighbour is often just a word that");
  console.log("  happened to sit beside it once.");

  // Optional extension: frequent words and PCA belong AFTER the core result.
  if (SHOW_FREQUENCY_EXTENSION) {
  // ── Run B: ignore the words that flood the corpus ───────────────────────
  const dropped = byFrequency.filter(([, n]) => n >= CUTOFF).map(([w]) => w);
  console.log(`\n  words occurring ${CUTOFF} times or more: ${dropped.join(", ")}`);
  console.log("  They appear in many windows, so they do little to distinguish WHICH");
  console.log("  word is at the centre — but they still dominate the gradient.");

  const b = buildPairs(corpus, WINDOW, CUTOFF);
  const runB = train(b.centres, b.contexts, V, D_MODEL, STEPS, LEARNING_RATE);
  const readerB = makeReader(runB.embedding, corpus);
  report(`B: ignore words seen ${CUTOFF}+ times`, b.centres.length, runB.losses, uniformLoss, readerB);

  console.log("\n─── the comparison ───");
  console.log(`  A  ${a.centres.length} pairs   within ${readerA.within.toFixed(3)}   ` +
    `across ${readerA.across.toFixed(3)}   gap ${readerA.gap.toFixed(3)}`);
  console.log(`  B  ${b.centres.length} pairs   within ${readerB.within.toFixed(3)}   ` +
    `across ${readerB.across.toFixed(3)}   gap ${readerB.gap.toFixed(3)}`);
  console.log("  The GAP barely moves. What changes is where the scale sits: with \"the\" in");
  console.log("  every window, every pair of words shares a context and picks up a baseline");
  console.log("  similarity from it. Drop it and unrelated words are closer to unaligned.");

  // ── The finished table, flattened to two dimensions ─────────────────────
  // PCA is a visualization, not a prerequisite for seeing the embedding learn.
  // It is opt-in because it also regenerates a tracked documentation asset.
  if (SHOW_PCA) {
    const rowsB = corpus.vocab.map((_, i) => readerB.row(i));
    const [axis1, axis2] = principalAxes(rowsB, 300);
    console.log("\n─── run B flattened to two dimensions ───");
    for (const word of [...ANIMALS, ...VEHICLES]) {
      const [x, y] = project(readerB.rowOf(word), axis1, axis2);
      console.log(`  ${word.padEnd(7)} (${x.toFixed(3).padStart(7)}, ${y.toFixed(3).padStart(7)})`);
    }

  // Written for the figure generator, so the doc's pictures come from this run.
  await Bun.write("docs/assets/deep-dives/ch-18-paragraph-run.json", JSON.stringify({
    wordCount: corpus.words.length, vocabSize: V, dModel: D_MODEL, window: WINDOW,
    uniformLoss, topWords: byFrequency.slice(0, 8),
    runA: { pairs: a.centres.length, losses: runA.losses, gap: readerA.gap,
            within: readerA.within, across: readerA.across,
            neighbours: Object.fromEntries([...ANIMALS, ...VEHICLES].map((w) => [w, readerA.nearest(w, 3)])) },
    runB: { pairs: b.centres.length, losses: runB.losses, gap: readerB.gap,
            within: readerB.within, across: readerB.across,
            neighbours: Object.fromEntries([...ANIMALS, ...VEHICLES].map((w) => [w, readerB.nearest(w, 3)])) },
    points: corpus.vocab.map((w, i) => ({ word: w, xy: project(readerB.row(i), axis1, axis2),
                                           count: corpus.counts.get(w) ?? 0 })),
  }));
  console.log("\n  wrote docs/assets/deep-dives/ch-18-paragraph-run.json");
  }
  }
} catch (error) {
  if (error instanceof Error && error.message.includes("Not implemented")) {
    console.log("  pending —", error.message);
    console.log("  core lab order: buildPairs, train, makeReader.");
    console.log("  Extensions: set SHOW_FREQUENCY_EXTENSION=true; then SHOW_PCA=true after principalAxes and project.");
  } else throw error;
}

// ─── STRETCH ─────────────────────────────────────────────────────────────────
// TODO 1: change WINDOW from 2 to 5 and watch the neighbour lists get worse,
//         not better. A wider window on a short corpus mostly adds noise.
//
// TODO 2: set CUTOFF to 6 so "and", "is" and "train" are dropped too. Does the
//         gap widen further, or does it start losing the vocabulary you can
//         even measure?
//
// TODO 3: replace PARAGRAPH with 250 words of your own, keeping two families
//         of words with distinct verbs. Does the split still appear?
//
// TODO 4: cluster all 87 rows by cosine similarity rather than testing the two
//         groups you already know about, and see whether the categories fall
//         out on their own.
//
// TODO 5: train with dModel = 2 and print the rows directly, no PCA at all.
//         The structure will be worse — but you are looking at the table
//         itself, not a two-dimensional shadow of it.
