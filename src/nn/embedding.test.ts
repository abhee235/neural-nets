/**
 * Tests for nn/embedding.ts
 * Chapter 18 — Token Embeddings
 *
 * Run: bun test src/nn/embedding.test.ts
 *
 * The running example is Ch 17's sentence, so the ids match that chapter:
 *
 *     "low lower"  →  [16, 4, 22, 11]      low  ' '  lowe  r
 *
 * Most tests use a deliberately tiny table so a row can be read at a glance.
 */
import { describe, it, expect } from "bun:test";
import { Embedding } from "./embedding.ts";
import { TensorValue } from "../autograd/grad.ts";
import { createTensor } from "../tensor/types.ts";
import { matMul } from "../tensor/linalg.ts";
import type { Tensor } from "../tensor/types.ts";

const EPSILON = 1e-6;

/** Read row `r` of a [rows, cols] tensor as a plain array. */
const row = (t: Tensor, r: number, cols: number) =>
  Array.from(t.data.slice(r * cols, (r + 1) * cols));

describe("Embedding constructor", () => {
  it("builds a [vocabSize, dModel] table", () => {
    // One row per vocabulary entry, one column per dimension. This is the
    // single largest parameter in most language models.
    const embedding = new Embedding(23, 16);
    expect(embedding.weight.data.shape).toEqual([23, 16]);
  });

  it("holds vocabSize x dModel learnable numbers", () => {
    // 23 x 16 = 368 for Ch 17's vocabulary. GPT-2's is 50257 x 768.
    expect(new Embedding(23, 16).weight.data.size).toBe(368);
  });

  it("exposes the table as exactly one parameter", () => {
    // The whole table is a single TensorValue, so the optimizer sees one leaf,
    // not vocabSize separate ones.
    const embedding = new Embedding(6, 4);
    const params = embedding.parameters();
    expect(params).toHaveLength(1);
    expect(params[0]).toBe(embedding.weight);
  });

  it("starts small, so no token shouts over the others", () => {
    // std 0.02 puts a dModel=16 row at length ~0.08. Ch 13's he init would
    // give ~1.37 — far too loud next to the positional signal added in Ch 19.
    const values = Array.from(new Embedding(200, 16).weight.data.data);
    const mean = values.reduce((a, b) => a + Math.abs(b), 0) / values.length;
    expect(mean).toBeLessThan(0.1);
  });

  it("does not give every row the same values", () => {
    // A constant table would make every token identical and no gradient could
    // ever separate them — the rows must start random.
    const w = new Embedding(6, 4).weight.data;
    expect(row(w, 0, 4)).not.toEqual(row(w, 1, 4));
  });
});

describe("Embedding.forward", () => {
  it("adds one axis of length dModel to the ids", () => {
    // [batch, seq] in, [batch, seq, dModel] out.
    const out = new Embedding(23, 4).forward(createTensor([16, 4, 22, 11], [1, 4]));
    expect(out.data.shape).toEqual([1, 4, 4]);
  });

  it("keeps whatever leading shape the ids had", () => {
    // A flat list of ids is just as valid as a batch — the rule is
    // [...ids.shape, dModel], not "always three axes".
    expect(new Embedding(10, 8).forward(createTensor([0, 2, 5, 9], [4])).data.shape)
      .toEqual([4, 8]);
    expect(new Embedding(10, 8).forward(createTensor([1, 2, 3, 4, 5, 6], [2, 3])).data.shape)
      .toEqual([2, 3, 8]);
  });

  it("returns exactly the table row the id names", () => {
    // The forward pass computes nothing. Every output number is a copy.
    const embedding = new Embedding(6, 4);
    const out = embedding.forward(createTensor([2], [1]));
    expect(Array.from(out.data.data)).toEqual(row(embedding.weight.data, 2, 4));
  });

  it("gives the same vector every time for the same id", () => {
    // Token 3 is token 3 wherever it appears — that is what makes the table a
    // vocabulary rather than a per-position parameter.
    const out = new Embedding(10, 8).forward(createTensor([3, 3, 3], [3]));
    const first = Array.from(out.data.data.slice(0, 8));
    expect(Array.from(out.data.data.slice(8, 16))).toEqual(first);
    expect(Array.from(out.data.data.slice(16, 24))).toEqual(first);
  });

  it("agrees with multiplying by a one-hot row, which is why lookup is valid", () => {
    // THE argument of the chapter. onehot(i) @ W selects row i, because every
    // other row is multiplied by zero. Same answer, 6x4 = 24 multiplies wasted.
    const embedding = new Embedding(6, 4);
    const onehot = new Float64Array(6);
    onehot[2] = 1;
    const viaMatMul = matMul({ data: onehot, shape: [1, 6], ndim: 2, size: 6 },
                             embedding.weight.data);
    const viaLookup = embedding.forward(createTensor([2], [1]));
    for (let d = 0; d < 4; d++) {
      expect(viaLookup.data.data[d]!).toBeCloseTo(viaMatMul.data[d]!, 12);
    }
  });

  it("treats a float-valued id as the integer it stands for", () => {
    // ids arrive in a Float64Array (Ch 16), so ids.data[i] is a number, not an
    // integer type. It must be truncated before being used as a row index.
    const embedding = new Embedding(6, 4);
    const out = embedding.forward(createTensor([2.0], [1]));
    expect(Array.from(out.data.data)).toEqual(row(embedding.weight.data, 2, 4));
  });

  it("looks up <pad> like any other id", () => {
    // Padding is a real entry in the batch and gets a real row. Ignoring it is
    // the attention mask's job in Part 5, not the embedding's.
    expect(() => new Embedding(6, 4).forward(createTensor([0, 0], [2]))).not.toThrow();
  });
});

describe("Embedding backward", () => {
  it("gives the table a gradient of the table's own shape", () => {
    const embedding = new Embedding(6, 3);
    embedding.forward(createTensor([2, 5, 2], [3])).sum().backward();
    expect(embedding.weight.grad!.shape).toEqual([6, 3]);
  });

  it("leaves rows nobody looked up at zero", () => {
    // Most rows are untouched by most batches. A token absent from this batch
    // learns nothing from it, and the optimizer must not move its row.
    const embedding = new Embedding(6, 3);
    embedding.forward(createTensor([2, 5, 2], [3])).sum().backward();
    for (const unused of [0, 1, 3, 4]) {
      expect(row(embedding.weight.grad!, unused, 3)).toEqual([0, 0, 0]);
    }
  });

  it("adds a repeated id's gradients instead of overwriting them", () => {
    // ids [2, 5, 2]: id 2 is looked up TWICE, so row 2 collects 1 + 1 = 2 while
    // row 5 collects 1. A scatter-ASSIGN would leave row 2 at 1 and quietly
    // train it on one occurrence instead of both — nothing would throw.
    const embedding = new Embedding(6, 3);
    embedding.forward(createTensor([2, 5, 2], [3])).sum().backward();
    expect(row(embedding.weight.grad!, 2, 3)).toEqual([2, 2, 2]);
    expect(row(embedding.weight.grad!, 5, 3)).toEqual([1, 1, 1]);
  });

  it("scales with how many times a row is used", () => {
    // Four uses of the same id give four times the gradient of one use.
    const once = new Embedding(6, 3);
    once.forward(createTensor([1], [1])).sum().backward();
    const fourTimes = new Embedding(6, 3);
    fourTimes.forward(createTensor([1, 1, 1, 1], [4])).sum().backward();
    expect(row(fourTimes.weight.grad!, 1, 3))
      .toEqual(row(once.weight.grad!, 1, 3).map((g) => g * 4));
  });

  it("matches a numerical gradient", () => {
    // The Ch 07 requirement for every differentiable op. The loss is
    // sum(forward(ids)), whose derivative with respect to a used weight cell is
    // how many times that cell's row was looked up.
    const embedding = new Embedding(6, 3);
    const ids = createTensor([2, 5, 2], [3]);
    const loss = () => {
      let total = 0;
      const out = embedding.forward(ids);
      for (const v of out.data.data) total += v;
      return total;
    };
    embedding.forward(ids).sum().backward();
    const analytic = Array.from(embedding.weight.grad!.data);

    const table = embedding.weight.data.data;   // mutate cells in place, not the field
    for (let k = 0; k < table.length; k++) {
      const original = table[k]!;
      table[k] = original + EPSILON;
      const up = loss();
      table[k] = original - EPSILON;
      const down = loss();
      table[k] = original;
      expect(analytic[k]!).toBeCloseTo((up - down) / (2 * EPSILON), 5);
    }
  });

  it("matches the chapter's hand derivation cell by cell", () => {
    // The worked example in "The backward pass": W is three rows of two, and
    // ids [2, 0, 2] look up row 2 twice. With a distinct upstream gradient per
    // output cell, dL/dW[r][c] is the sum of dL/dout[i][c] over the positions i
    // where ids[i] = r — so row 2 gets 1+5 and 2+6, row 0 gets 3 and 4, and
    // row 1, looked up by nobody, sums an empty list to zero.
    const embedding = new Embedding(3, 2);
    const table = [1, 2, 3, 4, 5, 6];
    for (let k = 0; k < table.length; k++) embedding.weight.data.data[k] = table[k]!;

    const out = embedding.forward(createTensor([2, 0, 2], [3]));
    expect(Array.from(out.data.data)).toEqual([5, 6, 1, 2, 5, 6]);

    // L = sum(out * G) makes dL/dout exactly G, one traceable number per cell.
    const G = new TensorValue(createTensor([1, 2, 3, 4, 5, 6], [3, 2]));
    out.mul(G).sum().backward();
    expect(Array.from(embedding.weight.grad!.data)).toEqual([3, 4, 0, 0, 6, 8]);
  });

  it("refuses a non-scalar root, so callers must reduce first", () => {
    // backward() seeds with ones, which only means dL/dL when L is one number.
    // An embedding output is never scalar, so .sum() comes first.
    expect(() => new Embedding(6, 3).forward(createTensor([1, 3], [2])).backward())
      .toThrow(/scalar root/);
  });

  it("routes each position's gradient to its own row", () => {
    // Three different ids, three different rows, no interaction between them.
    const embedding = new Embedding(6, 3);
    embedding.forward(createTensor([0, 3, 4], [3])).sum().backward();
    for (const used of [0, 3, 4]) {
      expect(row(embedding.weight.grad!, used, 3)).toEqual([1, 1, 1]);
    }
    for (const unused of [1, 2, 5]) {
      expect(row(embedding.weight.grad!, unused, 3)).toEqual([0, 0, 0]);
    }
  });
});
