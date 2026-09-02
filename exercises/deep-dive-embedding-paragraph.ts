/**
 * DEEP DIVE — Training an embedding table on a paragraph
 * ═══════════════════════════════════════════════════════
 * Prereq : src/nn/embedding.ts, linear.ts, losses.ts, optim/adam.ts
 * Run    : bun run exercises/deep-dive-embedding-paragraph.ts
 *
 * REFERENCE: docs/deep-dives/ch-18-embeddings-on-a-paragraph.md
 *
 * Chapter 18 showed a 6-word table converging on a hand-made corpus. This is
 * the same machinery on real prose: ~240 words, 87 distinct, trained until the
 * rows carry structure — and then measured rather than admired.
 *
 * The task is word2vec's skip-gram objective:
 *
 *     for each word, predict the words that surround it
 *
 * Nothing else. No labels, no categories, no similarity term anywhere in the
 * loss. If "dog" ends up near "cat", the only cause is that the two words keep
 * turning up in the same company.
 *
 * The run has two halves. The first trains on every word and finds structure
 * that is real but faint. The second finds out why, and fixes it.
 *
 * NOTE: nothing here is seeded — `randn` draws fresh numbers every run — so
 * the exact figures move a little each time. The gap between the two halves
 * does not.
 */
import { Embedding } from "../src/nn/embedding.ts";
import { Linear } from "../src/nn/linear.ts";
import { crossEntropyFromLogits } from "../src/nn/losses.ts";
import { Adam } from "../src/optim/adam.ts";
import { createTensor } from "../src/tensor/types.ts";
import type { Tensor } from "../src/tensor/types.ts";

// ─── The corpus ──────────────────────────────────────────────────────────────
// Written for this deep dive. Two families of things — animals and vehicles —
// each with its own verbs, plus shared scenery (garden, road, river) that both
// families touch. Nothing anywhere marks which word belongs to which family.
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
const ANIMALS = ["dog", "cat", "bird"];
const VEHICLES = ["car", "bus", "train"];

// ─── Tokenize: lowercase words, punctuation dropped ──────────────────────────
// Deliberately word-level, not the Ch 17 BPE. The point is to see what a WORD's
// row learns, and subword pieces would make the neighbour lists unreadable.
// A real model uses BPE; this is a microscope, not a model.
const words = PARAGRAPH.toLowerCase().match(/[a-z]+/g) ?? [];
const vocab = [...new Set(words)].sort();
const stoi = new Map(vocab.map((w, index) => [w, index]));
const V = vocab.length;

const counts = new Map<string, number>();
for (const word of words) counts.set(word, (counts.get(word) ?? 0) + 1);
const byFrequency = [...counts.entries()].sort((a, b) => b[1] - a[1]);

console.log("─── the corpus ───");
console.log(`  ${words.length} words, ${V} distinct`);
console.log(`  embedding table: ${V} x ${D_MODEL} = ${V * D_MODEL} learnable numbers`);
console.log(`  most frequent: ${byFrequency.slice(0, 6).map(([w, n]) => `${w}=${n}`).join("  ")}`);
const topWord = byFrequency[0]!;
console.log(`  "${topWord[0]}" alone is ${topWord[1]} of ${words.length} words — ` +
  `${((topWord[1] / words.length) * 100).toFixed(0)}% of the corpus`);

// ─── Skip-gram pairs: (centre word, one nearby word) ─────────────────────────
/** Build training pairs, optionally ignoring words that occur too often. */
function buildPairs(keepBelow: number): { centres: number[]; contexts: number[] } {
  const keep = (word: string) => (counts.get(word) ?? 0) < keepBelow;
  const centres: number[] = [];
  const contexts: number[] = [];
  for (let i = 0; i < words.length; i++) {
    if (!keep(words[i]!)) continue;
    for (let offset = -WINDOW; offset <= WINDOW; offset++) {
      const j = i + offset;
      if (offset === 0 || j < 0 || j >= words.length || !keep(words[j]!)) continue;
      centres.push(stoi.get(words[i]!)!);
      contexts.push(stoi.get(words[j]!)!);
    }
  }
  return { centres, contexts };
}

// ─── Train one table on one set of pairs ─────────────────────────────────────
function train(centres: number[], contexts: number[]): { embedding: Embedding; losses: number[] } {
  const N = centres.length;
  const embedding = new Embedding(V, D_MODEL);
  const head = new Linear(D_MODEL, V);
  const params = [...embedding.parameters(), ...head.parameters()];
  const optimizer = new Adam(params, LEARNING_RATE);

  const centreIds: Tensor = createTensor(centres, [N]);
  // The target is one-hot over the vocabulary: "this exact word sat next to it".
  const targetData = new Float64Array(N * V);
  for (let i = 0; i < N; i++) targetData[i * V + contexts[i]!] = 1;
  const targets: Tensor = { data: targetData, shape: [N, V], ndim: 2, size: targetData.length };

  const losses: number[] = [];
  for (let step = 0; step < STEPS; step++) {
    for (const p of params) p.zeroGrad();
    const loss = crossEntropyFromLogits(head.forward(embedding.forward(centreIds)), targets);
    loss.backward();
    optimizer.step();
    losses.push(loss.data.data[0]!);
  }
  return { embedding, losses };
}

// ─── Reading the finished table ──────────────────────────────────────────────
const norm = (a: number[]) => Math.sqrt(a.reduce((s, v) => s + v * v, 0));
const cosine = (a: number[], b: number[]) =>
  a.reduce((s, v, k) => s + v * b[k]!, 0) / (norm(a) * norm(b));

function makeReader(embedding: Embedding) {
  const row = (i: number) =>
    Array.from(embedding.weight.data.data.slice(i * D_MODEL, (i + 1) * D_MODEL));
  const rowOf = (word: string) => row(stoi.get(word)!);
  const nearest = (word: string, k = 4) =>
    vocab
      .map((other, i) => [other, cosine(rowOf(word), row(i))] as [string, number])
      .filter(([other]) => other !== word)
      .sort((a, b) => b[1] - a[1])
      .slice(0, k);
  /** Mean cosine between every cross pair of two word lists. */
  const meanPair = (a: string[], b: string[]) => {
    let total = 0, n = 0;
    for (const x of a) for (const y of b) {
      if (x === y) continue;
      total += cosine(rowOf(x), rowOf(y));
      n++;
    }
    return total / n;
  };
  const within = (meanPair(ANIMALS, ANIMALS) + meanPair(VEHICLES, VEHICLES)) / 2;
  const across = meanPair(ANIMALS, VEHICLES);
  // The GAP, not the ratio. `across` lands near zero once "the" is gone, and a
  // ratio with a near-zero denominator is not a measurement — over eight runs
  // it ranged from -24 to +12 while the gap barely moved.
  return { row, rowOf, nearest, meanPair, within, across, gap: within - across };
}

function report(label: string, pairs: number, losses: number[], reader: ReturnType<typeof makeReader>) {
  console.log(`\n─── ${label} ───`);
  console.log(`  ${pairs} training pairs, final loss ${losses[losses.length - 1]!.toFixed(4)}` +
    `   (a uniform guess scores ln(${V}) = ${Math.log(V).toFixed(4)})`);
  for (const word of [...ANIMALS, ...VEHICLES]) {
    console.log(`    ${word.padEnd(6)} ->  ${reader.nearest(word, 3)
      .map(([w, s]) => `${w} ${s.toFixed(2)}`).join("   ")}`);
  }
  console.log(`  within animals  ${reader.meanPair(ANIMALS, ANIMALS).toFixed(4)}`);
  console.log(`  within vehicles ${reader.meanPair(VEHICLES, VEHICLES).toFixed(4)}`);
  console.log(`  across          ${reader.across.toFixed(4)}`);
  console.log(`  GAP             ${reader.gap.toFixed(4)}  (within - across)`);
}

// ─── Run A: every word, including "the" ──────────────────────────────────────
const a = buildPairs(Infinity);
const runA = train(a.centres, a.contexts);
const readerA = makeReader(runA.embedding);
report("A: train on every word", a.centres.length, runA.losses, readerA);
console.log("  Structure is there — animals do sit closer to animals than to vehicles —");
console.log("  but it is faint, and the top neighbour is often a word that simply happened");
console.log("  to sit beside it once.");

// ─── Run B: ignore the words that flood the corpus ───────────────────────────
// word2vec calls this subsampling. Here one word does all the damage.
const CUTOFF = 12;
const dropped = byFrequency.filter(([, n]) => n >= CUTOFF).map(([w]) => w);
console.log(`\n  words occurring ${CUTOFF} times or more: ${dropped.join(", ")}`);
console.log("  Every window contains them, so they carry no information about WHICH");
console.log("  word is at the centre — but they dominate the gradient anyway.");

const b = buildPairs(CUTOFF);
const runB = train(b.centres, b.contexts);
const readerB = makeReader(runB.embedding);
report(`B: ignore words seen ${CUTOFF}+ times`, b.centres.length, runB.losses, readerB);

console.log("\n─── the comparison ───");
console.log(`  A  ${a.centres.length} pairs   within ${readerA.within.toFixed(3)}   across ${readerA.across.toFixed(3)}   gap ${readerA.gap.toFixed(3)}`);
console.log(`  B  ${b.centres.length} pairs   within ${readerB.within.toFixed(3)}   across ${readerB.across.toFixed(3)}   gap ${readerB.gap.toFixed(3)}`);
console.log("  The GAP barely moves. What changes is where the scale sits: with \"the\" in");
console.log("  every window every pair of words shares a context, and picks up a baseline");
console.log("  similarity from it. Drop it and unrelated words become genuinely unrelated.");
console.log("  (The two losses are NOT comparable — B is scored on a different, smaller set");
console.log("  of pairs, so a lower number there does not mean a better model.)");

// ─── A 2-D view, by power iteration (no libraries) ───────────────────────────
// PCA: centre the rows, then find the direction of greatest variance by
// repeatedly multiplying a guess by the covariance matrix. Whichever direction
// survives that is the one the data spreads along most.
function principalAxes(rows: number[][], iterations = 300): [number[], number[]] {
  const dim = rows[0]!.length;
  const mean = Array.from({ length: dim }, (_, d) =>
    rows.reduce((s, r) => s + r[d]!, 0) / rows.length);
  const centred = rows.map((r) => r.map((v, d) => v - mean[d]!));

  const covTimes = (vec: number[]) => {
    const out = new Array(dim).fill(0);
    for (const r of centred) {
      const dot = r.reduce((s, v, d) => s + v * vec[d]!, 0);   // how much of this row lies along vec
      for (let d = 0; d < dim; d++) out[d] += dot * r[d]!;
    }
    return out;
  };
  const unit = (v: number[]) => { const n = norm(v); return v.map((x) => x / n); };

  let first = unit(Array.from({ length: dim }, (_, d) => Math.sin(d + 1)));
  for (let i = 0; i < iterations; i++) first = unit(covTimes(first));

  let second = unit(Array.from({ length: dim }, (_, d) => Math.cos(d + 1)));
  for (let i = 0; i < iterations; i++) {
    const projected = covTimes(second);
    const overlap = projected.reduce((s, v, d) => s + v * first[d]!, 0);
    second = unit(projected.map((v, d) => v - overlap * first[d]!));   // keep it perpendicular
  }
  return [first, second];
}

const rowsB = vocab.map((_, i) => readerB.row(i));
const [axis1, axis2] = principalAxes(rowsB);
const project = (i: number): [number, number] => {
  const r = rowsB[i]!;
  return [r.reduce((s, v, d) => s + v * axis1[d]!, 0),
          r.reduce((s, v, d) => s + v * axis2[d]!, 0)];
};

console.log("\n─── run B flattened to two dimensions ───");
for (const word of [...ANIMALS, ...VEHICLES]) {
  const [x, y] = project(stoi.get(word)!);
  console.log(`  ${word.padEnd(7)} (${x.toFixed(3).padStart(7)}, ${y.toFixed(3).padStart(7)})`);
}

// Written for the figure generator, so the doc's pictures come from this run.
await Bun.write("docs/assets/deep-dives/ch-18-paragraph-run.json", JSON.stringify({
  wordCount: words.length, vocabSize: V, dModel: D_MODEL, window: WINDOW,
  uniformLoss: Math.log(V),
  topWords: byFrequency.slice(0, 8),
  runA: { pairs: a.centres.length, losses: runA.losses, gap: readerA.gap,
          within: readerA.within, across: readerA.across,
          neighbours: Object.fromEntries([...ANIMALS, ...VEHICLES].map((w) => [w, readerA.nearest(w, 3)])) },
  runB: { pairs: b.centres.length, losses: runB.losses, gap: readerB.gap,
          within: readerB.within, across: readerB.across,
          neighbours: Object.fromEntries([...ANIMALS, ...VEHICLES].map((w) => [w, readerB.nearest(w, 3)])) },
  points: vocab.map((w, i) => ({ word: w, xy: project(i), count: counts.get(w) ?? 0 })),
}));
console.log("\n  wrote docs/assets/deep-dives/ch-18-paragraph-run.json");
