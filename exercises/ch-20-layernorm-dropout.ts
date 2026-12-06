/**
 * EXERCISES — Ch 20: LayerNorm & Dropout
 * ════════════════════════════════════════
 * Prereq : src/nn/layernorm.ts + dropout.ts implemented
 * Run    : bun run exercises/ch-20-layernorm-dropout.ts
 *
 * LayerNorm stabilises training — without it, deep transformers diverge.
 * Dropout prevents co-adaptation (overfitting) during training.
 *
 * E0a–E0d check the six graph operations LayerNorm is built from (sub, div,
 * exp, log, sqrt, pow in src/autograd/grad.ts). They already run; the
 * LayerNorm and Dropout stages after them wait for this chapter's code.
 */
import { LayerNorm }    from "../src/nn/layernorm.ts";
import { Dropout }      from "../src/nn/dropout.ts";
import { TensorValue, checkTensorGradient } from "../src/autograd/grad.ts";
import { createTensor } from "../src/tensor/types.ts";

/** Run one stage; report "pending" for anything not built yet. */
function stage(title: string, body: () => void): void {
  console.log(`
─── ${title} ───`);
  try {
    body();
  } catch (error) {
    if (error instanceof Error && /not implemented/i.test(error.message)) {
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

// ─── E0: the six graph operations LayerNorm is built from ───────────────────
stage("E0a: sub — the broadcast case LayerNorm uses", () => {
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

stage("E0b: div — the quotient rule, then the broadcast divisor", () => {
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

stage("E0c: exp and log — one reads the output, the other the input", () => {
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

stage("E0d: sqrt and pow — two routes to the same derivative", () => {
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


// E1–E3 share one LayerNorm, so they run as one stage.
stage("E1–E3: LayerNorm — normalised rows, gamma and beta, gradients", () => {
// ─── E1: LayerNorm normalises each row ────────────────────────────────────────
// After LayerNorm, each row should have mean ≈ 0 and std ≈ 1.
const ln = new LayerNorm(4);
const x  = new TensorValue(createTensor([10, 20, 30, 40,  1, 2, 3, 4], [2, 4]));
const n  = ln.forward(x);

function rowStats(data: Float64Array, start: number, len: number) {
  const vals = Array.from(data).slice(start, start + len);
  const mean = vals.reduce((a, b) => a + b, 0) / len;
  const std  = Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / len);
  return { mean, std };
}
const row0 = rowStats(n.data.data, 0, 4);
const row1 = rowStats(n.data.data, 4, 4);
console.log("row 0 mean:", row0.mean.toFixed(6), "  expected: ≈ 0");
console.log("row 0 std :", row0.std.toFixed(6),  "  expected: ≈ 1");
console.log("row 1 mean:", row1.mean.toFixed(6), "  expected: ≈ 0");
console.log("row 1 std :", row1.std.toFixed(6),  "  expected: ≈ 1");

// ─── E2: Learnable gamma and beta ────────────────────────────────────────────
// gamma starts at 1 (no scaling), beta at 0 (no shift).
const [gamma, beta] = ln.parameters();
console.log("\ngamma initial:", Array.from(gamma!.data.data), "  expected: [1,1,1,1]");
console.log("beta  initial:", Array.from(beta!.data.data),  "  expected: [0,0,0,0]");

// ─── E3: LayerNorm gradient ───────────────────────────────────────────────────
n.backward();
console.log("\ngamma.grad:", Array.from(gamma!.grad!.data));
console.log("beta.grad :", Array.from(beta!.grad!.data));
});

stage("E4: Dropout — train vs eval mode", () => {
// ─── E4: Dropout — train vs eval mode ────────────────────────────────────────
const drop = new Dropout(0.5);
drop.train();
const xDrop  = new TensorValue(createTensor(Array.from({length: 1000}, () => 1.0), [1000]));
const outTrain = drop.forward(xDrop);
const zeros1k  = Array.from(outTrain.data.data).filter(v => v === 0).length;
console.log("\nDropout (train, p=0.5) zeros:", zeros1k, "  expected: ≈ 500 (±50)");
// Inverted dropout scales surviving activations by 1/(1-p) to preserve expected value.
const meanTrain = Array.from(outTrain.data.data).reduce((a, b) => a + b, 0) / 1000;
console.log("Mean after dropout:", meanTrain.toFixed(3), "  expected: ≈ 1.0 (inverted scaling)");

drop.eval();
const outEval = drop.forward(xDrop);
const zerosEval = Array.from(outEval.data.data).filter(v => v === 0).length;
console.log("Dropout (eval) zeros:", zerosEval, "  expected: 0");
});

// ─── STRETCH ─────────────────────────────────────────────────────────────────
// TODO: rebuild Ch 12's logSumExp from parts. On z = [1, 2, 3]:
//   take the max as a CONSTANT (a fresh TensorValue from .data — it carries
//   no gradient), then sub, exp, sum, log, and add the max back.
//   Expect the value 3.407606 and the gradient [0.090031, 0.244728, 0.665241]
//   (softmax of z) — the same as logSumExp from src/nn/losses.ts.
//
// TODO: compose the doc's LayerNorm row by hand. On x = [1, 2, 3, 6]:
//   x − mean(x), squared, mean, sqrt, divide.
//   Expect [-1.069045, -0.534522, 0, 1.603567]. Then run checkTensorGradient
//   on it: x reaches the output twice (through the numerator and through the
//   mean), and both paths must add up in x.grad.
//
// TODO: verify LayerNorm is invariant to input scale.
//   ln.forward(x) and ln.forward(10*x) should give identical outputs.
