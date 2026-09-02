/**
 * EXERCISES — Ch 18: Token Embeddings
 * ═════════════════════════════════════
 * Prereq : src/nn/embedding.ts implemented
 * Run    : bun run exercises/ch-18-embeddings.ts
 *
 * REFERENCE: docs/part-4-tokenizer-and-inputs/ch-18-token-embeddings.md
 *
 * Ch 17 turned text into integers. An integer is a name, not a quantity —
 * id 22 is not 1.375 times id 16. An embedding replaces each id with a row of
 * learned numbers, so tokens can be near or far from each other in more than
 * one way.
 *
 * The running example is Ch 17's sentence:
 *
 *     "low lower"  →  [16, 4, 22, 11]      low  ' '  lowe  r
 */
import { Embedding } from "../src/nn/embedding.ts";
import { createTensor } from "../src/tensor/types.ts";
import { matMul } from "../src/tensor/linalg.ts";

const IDS = [16, 4, 22, 11];
const TOKENS = ["low", "' '", "lowe", "r"];

/** Print a row of numbers at a readable width. */
const fmt = (xs: ArrayLike<number>, from = 0, n = 4) =>
  Array.from({ length: n }, (_, k) => (xs[from + k] as number).toFixed(3).padStart(7)).join(" ");

function stage(title: string, body: () => void): void {
  console.log(`\n─── ${title} ───`);
  try {
    body();
  } catch (error) {
    if (error instanceof Error && /not implemented/i.test(error.message)) {
      console.log("  pending —", error.message);
    } else throw error;
  }
}

// ─── E1: the table, and what it costs ────────────────────────────────────────
stage("E1: the embedding table", () => {
  const embedding = new Embedding(23, 4);           // Ch 17's vocabulary, tiny dModel
  console.log("  weight shape     ", embedding.weight.data.shape, " [vocabSize, dModel]");
  console.log("  learnable numbers", embedding.weight.data.size, " = 23 x 4");
  console.log("  parameters()     ", embedding.parameters().length, "entry — the whole table is ONE leaf");
  // The table is usually the largest single parameter in a language model.
  console.log("  GPT-2 for scale  ", (50257 * 768).toLocaleString("en-US"),
    "numbers — about 31% of its ~124M parameters");
});

// ─── E2: lookup is a copy, not a computation ─────────────────────────────────
stage("E2: forward copies one row per id", () => {
  const embedding = new Embedding(23, 4);
  const out = embedding.forward(createTensor(IDS, [1, 4]));
  console.log("  ids   shape [1, 4]  ->  output shape", out.data.shape, " one axis added");
  for (let i = 0; i < IDS.length; i++) {
    console.log(`    id ${String(IDS[i]).padStart(2)}  ${TOKENS[i]!.padEnd(6)} ->${fmt(out.data.data, i * 4)}`);
  }
  // Every number above is a copy of a number already in the table.
  const rowFromTable = fmt(embedding.weight.data.data, IDS[0]! * 4);
  console.log(`  table row ${IDS[0]}      ->${rowFromTable}   identical to the first output row`);
});

// ─── E3: why a lookup is legitimate ──────────────────────────────────────────
stage("E3: one-hot times the table IS the row", () => {
  const embedding = new Embedding(6, 4);
  const onehot = new Float64Array(6);
  onehot[2] = 1;                                     // the "honest" encoding of id 2
  const viaMatMul = matMul({ data: onehot, shape: [1, 6], ndim: 2, size: 6 },
                           embedding.weight.data);
  const viaLookup = embedding.forward(createTensor([2], [1]));
  console.log("  onehot(2) @ W   ->", fmt(viaMatMul.data));
  console.log("  forward([2])    ->", fmt(viaLookup.data.data));
  console.log("  same numbers?     ", Array.from({ length: 4 },
    (_, d) => Math.abs(viaMatMul.data[d]! - viaLookup.data.data[d]!) < 1e-12).every(Boolean));
  console.log("  the matMul did 6 x 4 = 24 multiplies to fetch 4 numbers it could have copied.");
  console.log("  at GPT-2's size that is 38,597,376 multiplies to fetch 768 numbers.");
});

// ─── E4: one-hot cannot say two tokens are alike ─────────────────────────────
stage("E4: every one-hot is the same distance from every other", () => {
  const V = 23;
  const distance = (i: number, j: number) => {
    let sum = 0;
    for (let k = 0; k < V; k++) {
      const d = (k === i ? 1 : 0) - (k === j ? 1 : 0);
      sum += d * d;
    }
    return Math.sqrt(sum);
  };
  for (const [a, b] of [[4, 16], [16, 22], [4, 22]] as const) {
    console.log(`  distance( onehot(${String(a).padStart(2)}), onehot(${b}) ) = ${distance(a, b).toFixed(6)}`);
  }
  console.log(`  all equal sqrt(2) = ${Math.SQRT2.toFixed(6)} — no pair is closer than any other,`);
  console.log("  so one-hot has no way to record that two tokens are related. A learned table does.");
});

// ─── E5: same id, same vector ────────────────────────────────────────────────
stage("E5: a token is the same wherever it appears", () => {
  const embedding = new Embedding(10, 8);
  const out = embedding.forward(createTensor([3, 3, 3], [3]));
  const first = Array.from(out.data.data.slice(0, 8));
  const second = Array.from(out.data.data.slice(8, 16));
  console.log("  three copies of id 3 give identical rows:", first.every((v, i) => v === second[i]));
  console.log("  that is what makes the table a VOCABULARY rather than a per-position parameter.");
});

// ─── E6: backward is a scatter-add ───────────────────────────────────────────
stage("E6: gradients land only on the rows that were used", () => {
  const embedding = new Embedding(6, 3);
  // id 2 appears TWICE, id 5 once, and rows 0, 1, 3, 4 not at all.
  // .sum() first — backward() throws on a non-scalar root.
  embedding.forward(createTensor([2, 5, 2], [3])).sum().backward();
  const grad = embedding.weight.grad!;
  for (let r = 0; r < 6; r++) {
    const uses = [2, 5, 2].filter((x) => x === r).length;
    console.log(`    row ${r}  grad =${fmt(grad.data, r * 3, 3)}   looked up ${uses}x`);
  }
  console.log("  row 2 holds 2, not 1: the two lookups ADD. Assigning would throw one away");
  console.log("  and train that token on half its occurrences — silently, with no error.");
  console.log("  rows nobody used stay at 0, so the optimizer leaves them exactly where they are.");
});

// ─── STRETCH ─────────────────────────────────────────────────────────────────
// TODO 1: build an Embedding(23, 16) and measure the mean length of a row.
//         Compare it to 0.02 * sqrt(16). Then rebuild with std 1.0 instead and
//         measure again — which one would drown Ch 19's positional signal?
//
// TODO 2: encode a real sentence with the Ch 17 tokenizer, embed it, and print
//         the output shape. Predict the shape before running it.
//
// TODO 3: run backward twice without zeroGrad() in between and watch the
//         gradients double. This is the same accumulation that makes a
//         repeated id collect two contributions — and the reason the training
//         loop in Ch 15 calls zeroGrad() every step.
//
// TODO 4: cosine similarity between two rows of an untrained table is near
//         zero, because random vectors in many dimensions are nearly
//         orthogonal. Measure it for dModel 4, 16 and 256. Which gets closer
//         to zero, and why does that make a large dModel a good starting point?
