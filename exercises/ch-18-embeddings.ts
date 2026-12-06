/**
 * EXERCISES — Ch 18: Token Embeddings
 * ═════════════════════════════════════
 * Prereq : src/nn/embedding.ts, and TensorValue.gather and the leading-axes
 *          matMul in src/autograd/grad.ts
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
 *
 * E1–E7 are the embedding itself. E8–E12 hand its [batch, seq, dModel] output
 * to the next layer: matMul over leading axes, and Linear on a batch.
 *
 * A stage whose method is not written yet prints "pending" instead of
 * crashing, so run this file after every step of the doc's "Build it" list.
 */
import { Embedding } from "../src/nn/embedding.ts";
import { Linear } from "../src/nn/linear.ts";
import { TensorValue, checkTensorGradient } from "../src/autograd/grad.ts";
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
    if (error instanceof Error && /not implemented|requires 2-D/i.test(error.message)) {
      console.log("  pending —", error.message);
    } else throw error;
  }
}

/** Six decimals, the doc's precision. */
const show = (values: ArrayLike<number>): string =>
  Array.from(values, (v) => Number(v.toFixed(6))).join(", ");

/** One line: what you got, and what the doc says you should get. */
function report(label: string, actual: ArrayLike<number>, expected: string): void {
  console.log(`  ${label.padEnd(22)} [${show(actual)}]`);
  console.log(`  ${"".padEnd(22)} expected [${expected}]`);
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

// ─── E7: an id outside the table is an error, not a NaN ──────────────────────
stage("E7: ids are checked before anything is copied", () => {
  const embedding = new Embedding(23, 4);
  for (const bad of [23, -1, 16.7]) {
    try {
      embedding.forward(createTensor([bad], [1]));
      console.log(`  id ${bad}: no error — gather should have refused it`);
    } catch (error) {
      console.log(`  id ${String(bad).padEnd(4)} → ${(error as Error).message}`);
    }
  }
  console.log("  reading past the table would give undefined, then NaN, with no error at all.");
});

// ─── E8: the wall — hand the batch to the next layer ─────────────────────────
stage("E8: Linear(4, 23) on the batch [2, 4, 4]", () => {
  const embedding = new Embedding(23, 4);
  // "low lower" and "low lowest", four tokens each: ids [2, 4].
  const x = embedding.forward(createTensor([16, 4, 22, 11, 16, 4, 16, 18], [2, 4]));
  console.log("  embedding output:", x.data.shape, "  [batch, seq, dModel]");
  const scores = new Linear(4, 23).forward(x);
  // With the 2-D matMul of Ch 10 this throws "matMul requires 2-D tensors".
  console.log("  Linear(4, 23)   :", scores.data.shape, "  expected: [2, 4, 23] — one score per token");
});

// ─── E9: a pair of stacks — each entry multiplies on its own ─────────────────
stage("E9: [2,2,3] @ [2,3,4] — entry 0 is Ch 10's GRAPH 2", () => {
  const A = new TensorValue(createTensor([1, 2, 3, 4, 5, 6, 1, 0, 1, 0, 2, 0], [2, 2, 3]));
  const B = new TensorValue(
    createTensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, ...new Array<number>(12).fill(1)], [2, 3, 4]),
  );
  const Z = A.matMul(B);
  report("Z", Z.data.data, "38, 44, 50, 56, 83, 98, 113, 128, 2, 2, 2, 2, 2, 2, 2, 2");
  Z.sum().backward();
  report("A.grad", A.grad!.data, "10, 26, 42, 10, 26, 42, 4, 4, 4, 4, 4, 4");
  report("B.grad", B.grad!.data, "5×4, 7×4, 9×4, then 1×4, 2×4, 1×4");
  // Entry 1 changed nothing in entry 0: Ch 10's numbers come back untouched.
});

// ─── E10: one weight shared by both entries — its gradient is the sum ────────
stage("E10: [2,2,3] @ shared W [3,4] — W.grad = 5+1, 7+2, 9+1", () => {
  const stackValues = [1, 2, 3, 4, 5, 6, 1, 0, 1, 0, 2, 0];
  const weightValues = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

  // The cross-check first: flatten the leading axis into four plain rows and
  // use the 2-D path. This part runs even before the upgrade.
  const flatA = new TensorValue(createTensor(stackValues, [2, 2, 3]));
  const flatW = new TensorValue(createTensor(weightValues, [3, 4]));
  flatA.reshape([4, 3]).matMul(flatW).sum().backward();
  report("W.grad (flattened 2-D)", flatW.grad!.data, "6×4, 9×4, 10×4");

  // The N-D call: W is shared by both entries, so it collects both.
  const A = new TensorValue(createTensor(stackValues, [2, 2, 3]));
  const W = new TensorValue(createTensor(weightValues, [3, 4]));
  const Z = A.matMul(W);
  report("Z", Z.data.data, "38, 44, 50, 56, 83, 98, 113, 128, 10, 12, 14, 16, 10, 12, 14, 16");
  Z.sum().backward();
  report("W.grad (N-D call)", W.grad!.data, "6×4, 9×4, 10×4 — the same");
});

// ─── E11: Linear on two sentences — Ch 13's hand-set layer ───────────────────
stage("E11: Linear on x [2,3,2] — every token row on its own", () => {
  const layer = new Linear(2, 3);
  layer.weight.data = createTensor([1, 0, 0, 1, 0.5, 0.5], [3, 2]);
  layer.bias!.data = createTensor([0, 0, 1.5], [3]);
  const x = new TensorValue(createTensor([1, 2, 0, 0, 5, 6, 1, 0, 0, 1, 2, 2], [2, 3, 2]));
  const y = layer.forward(x);
  report("y", y.data.data, "1, 2, 3, 0, 0, 1.5, 5, 6, 7, 1, 0, 2, 0, 1, 2, 2, 2, 3.5");
  y.sum().backward();
  report("b.grad", layer.bias!.grad!.data, "6, 6, 6");
  report("W.grad", layer.weight.grad!.data, "9, 11, 9, 11, 9, 11");
  report("x.grad", x.grad!.data, "1.5 for every entry");
});

// ─── E12: attention-shaped matmuls ───────────────────────────────────────────
stage("E12: Q @ Kᵀ on [2,3,4] and the four-axis [2,2,3,4] @ [2,2,4,3]", () => {
  const values = (count: number, step: number) =>
    Array.from({ length: count }, (_, i) => ((i * step) % 7) - 3);
  const Q = new TensorValue(createTensor(values(24, 3), [2, 3, 4]));
  const K = new TensorValue(createTensor(values(24, 5), [2, 3, 4]));
  // Kᵀ swaps K's last two axes only: [2,3,4] → [2,4,3].
  const scores = Q.matMul(K.transpose([0, 2, 1]));
  console.log("  scores shape:", scores.data.shape, "  expected: [2, 3, 3]");
  console.log("  gradient check (Q and K):", checkTensorGradient(
    (ins) => ins[0]!.matMul(ins[1]!.transpose([0, 2, 1])),
    [new TensorValue(Q.data), new TensorValue(K.data)],
  ));

  const heads = new TensorValue(createTensor(values(48, 5), [2, 2, 3, 4]));
  const keysT = new TensorValue(createTensor(values(48, 3), [2, 2, 4, 3]));
  console.log("  four-axis shape:", heads.matMul(keysT).data.shape, "  expected: [2, 2, 3, 3]");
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
//
// TODO 5: time the one-hot route against gather for vocabSize = 5000,
//         dModel = 64, 256 ids. Same numbers, very different cost — the doc's
//         50,257 × 768 argument at a size you can run.
