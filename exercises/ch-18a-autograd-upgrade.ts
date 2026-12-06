/**
 * EXERCISES — Ch 18a: The Autograd Upgrade
 * ════════════════════════════════════════
 * Prereq : the Ch 18a work in src/autograd/grad.ts — sub, div, exp, log,
 *          sqrt, pow, gather, and matMul with leading axes
 * Run    : bun run exercises/ch-18a-autograd-upgrade.ts
 *
 * REFERENCE: docs/part-4-tokenizer-and-inputs/ch-18a-autograd-upgrade.md
 *
 * From Ch 18 on, a batch is a stack of sentences, [batch, seq, dModel], and
 * the autograd layer has to read it: matMul over leading axes, the six
 * elementwise ops LayerNorm needs, and the embedding lookup with its
 * scatter-add backward. Every number printed below is one the doc derives.
 *
 * A stage whose method is not written yet prints "pending" instead of
 * crashing, so run this file after every step of the doc's "Build it" list.
 */
import { TensorValue, checkTensorGradient } from "../src/autograd/grad.ts";
import { Linear } from "../src/nn/linear.ts";
import { createTensor } from "../src/tensor/types.ts";

/** Run one exercise; report "pending" for anything not built yet. */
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

// ─── E1: the wall that opens the chapter ─────────────────────────────────────
stage("E1: Linear(4, 5) on a batch of sentences [2, 3, 4]", () => {
  const sentences = new TensorValue(createTensor(Array.from({ length: 24 }, (_, i) => i / 10), [2, 3, 4]));
  const y = new Linear(4, 5).forward(sentences);
  // Before the upgrade this throws "matMul requires 2-D tensors".
  console.log("  output shape:", y.data.shape, "  expected: [2, 3, 5]");
});

// ─── E2: a pair of stacks — each entry multiplies on its own ─────────────────
stage("E2: [2,2,3] @ [2,3,4] — entry 0 is Ch 10's GRAPH 2", () => {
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

// ─── E3: one weight shared by both entries — its gradient is the sum ─────────
stage("E3: [2,2,3] @ shared W [3,4] — W.grad = 5+1, 7+2, 9+1", () => {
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

// ─── E4: the six missing operations, each against its gradient check ────────
stage("E4a: sub — the broadcast case LayerNorm uses", () => {
  const x = new TensorValue(createTensor([1, 2, 3, 4, 6, 8], [2, 3]));
  const m = new TensorValue(createTensor([2, 6], [2, 1]));
  const centred = x.sub(m);
  report("x − m", centred.data.data, "-1, 0, 1, -2, 0, 2");
  centred.sum().backward();
  report("m.grad", m.grad!.data, "-3, -3");
  console.log("  gradient check:", checkTensorGradient((ins) => ins[0]!.sub(ins[1]!), [
    new TensorValue(x.data), new TensorValue(m.data),
  ]));
});

stage("E4b: div — the quotient rule, then the broadcast divisor", () => {
  const a = new TensorValue(createTensor([6, 1], [2]));
  const b = new TensorValue(createTensor([3, 4], [2]));
  a.div(b).sum().backward();
  report("a.grad = 1/b", a.grad!.data, "0.333333, 0.25");
  report("b.grad = −a/b²", b.grad!.data, "-0.666667, -0.0625");

  const rows = new TensorValue(createTensor([2, 4, 6, 8], [2, 2]));
  const scale = new TensorValue(createTensor([2, 4], [2, 1]));
  rows.div(scale).sum().backward();
  report("scale.grad", scale.grad!.data, "-1.5, -0.875");
  console.log("  gradient check:", checkTensorGradient((ins) => ins[0]!.div(ins[1]!), [
    new TensorValue(rows.data), new TensorValue(scale.data),
  ]));
});

stage("E4c: exp and log — one reads the output, the other the input", () => {
  const x = new TensorValue(createTensor([0, 1, 2], [3]));
  const e = x.exp();
  e.sum().backward();
  report("exp(x)", e.data.data, "1, 2.718282, 7.389056");
  report("x.grad (= exp(x))", x.grad!.data, "1, 2.718282, 7.389056");

  const y = new TensorValue(createTensor([1, 2, 4], [3]));
  const l = y.log();
  l.sum().backward();
  report("log(y)", l.data.data, "0, 0.693147, 1.386294");
  report("y.grad (= 1/y)", y.grad!.data, "1, 0.5, 0.25");

  const z = new TensorValue(createTensor([-1, 0.5, 2], [3]));
  z.exp().log().sum().backward();
  report("grad of log(exp(z))", z.grad!.data, "1, 1, 1");
  console.log("  gradient checks:",
    checkTensorGradient((ins) => ins[0]!.exp(), [new TensorValue(createTensor([-1, 0, 1.5], [3]))]),
    checkTensorGradient((ins) => ins[0]!.log(), [new TensorValue(createTensor([0.5, 1.5, 3], [3]))]));
});

stage("E4d: sqrt and pow — two routes to the same derivative", () => {
  const x = new TensorValue(createTensor([1, 4, 9], [3]));
  x.sqrt().sum().backward();
  report("sqrt grad 1/(2√x)", x.grad!.data, "0.5, 0.25, 0.166667");

  for (const n of [2, 3, -1, 0.5]) {
    const base = new TensorValue(createTensor([1, 2, 3], [3]));
    base.pow(n).sum().backward();
    const expected: Record<number, string> = {
      2: "2, 4, 6", 3: "3, 12, 27", [-1]: "-1, -0.25, -0.111111", 0.5: "0.5, 0.353553, 0.288675",
    };
    report(`pow(${n}) grad`, base.grad!.data, expected[n]!);
  }
  console.log("  gradient checks:",
    checkTensorGradient((ins) => ins[0]!.sqrt(), [new TensorValue(createTensor([0.25, 2, 5], [3]))]),
    checkTensorGradient((ins) => ins[0]!.pow(3), [new TensorValue(createTensor([0.5, 1.5, 2], [3]))]));
});

// ─── E5: the embedding lookup and its scatter-add ────────────────────────────
stage("E5: gather — \"the cat sat\", \"the mat sat\"", () => {
  //                                 the       cat       sat       on        mat
  const table = new TensorValue(createTensor([0.1, 0.2, 1.1, 1.2, 2.1, 2.2, 3.1, 3.2, 4.1, 4.2], [5, 2]));
  const ids = createTensor([0, 1, 2, 0, 4, 2], [2, 3]);
  const out = table.gather(ids);
  console.log("  out shape:", out.data.shape, "  expected: [2, 3, 2]");
  report("out", out.data.data, "0.1, 0.2, 1.1, 1.2, 2.1, 2.2, 0.1, 0.2, 4.1, 4.2, 2.1, 2.2");

  const upstream = new TensorValue(createTensor([1, 0, 0, 1, 2, 2, 3, 1, 1, 1, 0, 4], [2, 3, 2]));
  out.mul(upstream).sum().backward();
  report("table.grad", table.grad!.data, "4, 1, 0, 1, 2, 6, 0, 0, 1, 1");
  console.log("  the = 1+3, 0+1 · sat = 2+0, 2+4 · on was never picked → 0, 0");

  console.log("  gradient check:", checkTensorGradient(
    (ins) => ins[0]!.gather(ids).mul(upstream),
    [new TensorValue(table.data)],
  ));
});

// ─── E6: Linear on two sentences — Ch 13's hand-set layer ────────────────────
stage("E6: Linear on x [2,3,2] — every token row on its own", () => {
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

// ─── E7: attention-shaped matmuls ────────────────────────────────────────────
stage("E7: Q @ Kᵀ on [2,3,4] and the four-axis [2,2,3,4] @ [2,2,4,3]", () => {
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
// TODO 1: rebuild Ch 12's logSumExp from parts. On z = [1, 2, 3]:
//   take the max as a CONSTANT (a fresh TensorValue from .data — it carries
//   no gradient), then sub, exp, sum, log, and add the max back.
//   Expect the value 3.407606 and the gradient [0.090031, 0.244728, 0.665241]
//   (softmax of z) — the same as logSumExp from src/nn/losses.ts.
//
// TODO 2: compose the doc's LayerNorm row by hand. On x = [1, 2, 3, 6]:
//   x − mean(x), squared, mean, sqrt, divide.
//   Expect [-1.069045, -0.534522, 0, 1.603567]. Then run checkTensorGradient
//   on it: x reaches the output twice (through the numerator and through the
//   mean), and both paths must add up in x.grad.
//
// TODO 3: time the one-hot route against gather for vocabSize = 5000,
//   dModel = 64, 256 ids. Same numbers, very different cost — the doc's
//   50,257 × 768 argument at a size you can run.
