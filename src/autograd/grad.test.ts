/**
 * Tests for autograd/grad.ts
 * Chapter 10 — Tensor Autograd Bridge
 *
 * Run: bun test src/autograd/grad.test.ts
 *
 * The fixtures are the chapter's own running examples, so every expected
 * number below is one derived by hand in the doc:
 *
 *   GRAPH 1 (doc sections 2-6):  L = sum((A×B) + d)
 *       A all 2 [2,3], B all -3 [2,3], d = [10,10,10] [1,3]
 *       → C all -6, Z all 4, L = 24
 *       → A.grad all -3, B.grad all 2, d.grad = [2,2,2]
 *
 *   GRAPH 2 (doc section 8):     L = sum(A @ B)
 *       A = 1..6 [2,3], B = 1..12 [3,4]  →  L = 610
 *       → A.grad rows [10,26,42], B.grad rows of 5s/7s/9s
 *
 * Chapter 18 — Token Embeddings, and Chapter 20 — LayerNorm (blocks at the
 * end of this file): matMul with leading axes and gather (Ch 18); sub, div,
 * exp, log, sqrt, pow (Ch 20). GRAPH 2 returns as batch entry 0.
 *   Docs: docs/part-4-tokenizer-and-inputs/ch-18-token-embeddings.md
 *         docs/part-4-tokenizer-and-inputs/ch-20-layernorm-dropout.md
 */
import { describe, it, expect } from "bun:test";
import { TensorValue, sumToShape, checkTensorGradient } from "./grad.ts";
import { topoSortTensor } from "./engine.ts";
import { createTensor, type Tensor } from "../tensor/types.ts";
import { ones } from "../tensor/creation.ts";
import { matMul, transpose } from "../tensor/linalg.ts";

const EPSILON = 1e-6;
const close = (a: number, b: number) => Math.abs(a - b) < EPSILON;

/** Fresh GRAPH 1 leaves — a fresh graph per backward pass, as Ch 08 taught. */
function graph1() {
  return {
    A: new TensorValue(createTensor([2, 2, 2, 2, 2, 2], [2, 3])),
    B: new TensorValue(createTensor([-3, -3, -3, -3, -3, -3], [2, 3])),
    d: new TensorValue(createTensor([10, 10, 10], [1, 3])),
  };
}

/** Fresh GRAPH 2 leaves. */
function graph2() {
  return {
    A: new TensorValue(createTensor([1, 2, 3, 4, 5, 6], [2, 3])),
    B: new TensorValue(
      createTensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [3, 4]),
    ),
  };
}

describe("sumToShape", () => {
  it("sums over broadcast axes to recover the original shape", () => {
    // The exercise's four-row bias: each of d's 3 entries was copied into
    // 4 rows, so each collects 4 gradients of 1 — the doc's [4,4,4].
    const tall = sumToShape(ones([4, 3]), [1, 3]);
    expect(tall.shape).toEqual([1, 3]);
    expect(Array.from(tall.data)).toEqual([4, 4, 4]);

    // GRAPH 1's own d: two rows → [2,2,2] (doc section 4, entry by entry).
    const g1 = sumToShape(ones([2, 3]), [1, 3]);
    expect(g1.shape).toEqual([1, 3]);
    expect(Array.from(g1.data)).toEqual([2, 2, 2]);

    // Case 2, the keepDims trap (doc section 6): [3,4] → [3,1] must keep the
    // size-1 axis — same numbers as [3] but only [3,1] preserves the shape.
    const stretched = sumToShape(
      createTensor([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], [3, 4]),
      [3, 1],
    );
    expect(stretched.shape).toEqual([3, 1]);
    expect(Array.from(stretched.data)).toEqual([4, 8, 12]);
  });

  it("is a no-op when grad already has the target shape", () => {
    // Every caller relies on this being safe to call unconditionally.
    const grad = createTensor([1, 2, 3, 4, 5, 6], [2, 3]);
    const result = sumToShape(grad, [2, 3]);
    expect(result.shape).toEqual([2, 3]);
    expect(Array.from(result.data)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it("[3,4] summed to [1,4] reduces axis 0", () => {
    // Distinct values so the reduced AXIS is unambiguous: the result must be
    // the column sums (1+5+9, 2+6+10, …), not the row sums.
    const grad = createTensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [3, 4]);
    const result = sumToShape(grad, [1, 4]);
    expect(result.shape).toEqual([1, 4]);
    expect(Array.from(result.data)).toEqual([15, 18, 21, 24]);
  });
});

describe("TensorValue — forward", () => {
  it("add output shape matches the broadcast shape", () => {
    // GRAPH 1's Z = C + d: [2,3] + [1,3] broadcasts to [2,3], all 4s.
    const C = new TensorValue(createTensor([-6, -6, -6, -6, -6, -6], [2, 3]));
    const { d } = graph1();
    const Z = C.add(d);
    expect(Z.data.shape).toEqual([2, 3]);
    expect(Array.from(Z.data.data)).toEqual([4, 4, 4, 4, 4, 4]);
    // The graph records both parents, in operand order — backward needs it.
    expect(Z._inputs[0]).toBe(C);
    expect(Z._inputs[1]).toBe(d);
  });

  it("matMul output shape is (M,N) for (M,K) × (K,N)", () => {
    // GRAPH 2: [2,3] @ [3,4] → [2,4], with section 8's exact values.
    const { A, B } = graph2();
    const Z = A.matMul(B);
    expect(Z.data.shape).toEqual([2, 4]);
    expect(Array.from(Z.data.data)).toEqual([38, 44, 50, 56, 83, 98, 113, 128]);
  });

  it("sum reduces to a scalar when no axis is given", () => {
    // GRAPH 1's L = sum(Z) = 24, shape [] — the single number backward()
    // requires as its root.
    const Z = new TensorValue(createTensor([4, 4, 4, 4, 4, 4], [2, 3]));
    const L = Z.sum();
    expect(L.data.shape).toEqual([]);
    expect(L.data.size).toBe(1);
    expect(L.data.data[0]).toBe(24);
  });
});

describe("TensorValue — backward", () => {
  it("add backward: each input receives the upstream gradient", () => {
    // Addition is the router: local derivative 1, so with same shapes each
    // parent receives the upstream gradient unchanged.
    const x = new TensorValue(createTensor([1, 2, 3, 4], [2, 2]));
    const y = new TensorValue(createTensor([10, 20, 30, 40], [2, 2]));
    x.add(y).sum().backward();
    expect(x.grad?.shape).toEqual([2, 2]);
    expect(Array.from(x.grad!.data)).toEqual([1, 1, 1, 1]);
    expect(Array.from(y.grad!.data)).toEqual([1, 1, 1, 1]);
  });

  it("add backward with broadcast: grad is summed to original shape", () => {
    // GRAPH 1's d: one row used in TWO rows collects 1+1 per entry — and the
    // shape invariant holds: d.grad has d's own shape [1,3], not Z's [2,3].
    const C = new TensorValue(createTensor([-6, -6, -6, -6, -6, -6], [2, 3]));
    const { d } = graph1();
    C.add(d).sum().backward();
    expect(d.grad?.shape).toEqual([1, 3]);
    expect(Array.from(d.grad!.data)).toEqual([2, 2, 2]);
    // C needed no summing — the no-op sumToShape case.
    expect(Array.from(C.grad!.data)).toEqual([1, 1, 1, 1, 1, 1]);
  });

  it("mean backward distributes grad/n to each element", () => {
    // Forward must BE mean: 24/6 = 4 (a sum-forward bug would give 24).
    const Z = new TensorValue(createTensor([4, 4, 4, 4, 4, 4], [2, 3]));
    const m = Z.mean();
    expect(m.data.data[0]).toBe(4);
    m.backward();
    // Each of the 6 elements contributed 1/6 of the mean.
    expect(Z.grad!.data.every((g) => close(g, 1 / 6))).toBe(true);

    // The which-n pitfall: with an axis, n is the AXIS length (3), not size.
    const R = new TensorValue(createTensor([3, 1, 5, 4, 2, 0], [2, 3]));
    R.mean(1).sum().backward();
    expect(R.grad!.data.every((g) => close(g, 1 / 3))).toBe(true);
  });

  it("matMul backward: dA = dZ @ Bᵀ, dB = Aᵀ @ dZ", () => {
    // GRAPH 2, exactly as section 8 derives it cell by cell: each A.grad
    // entry is the sum of the matching ROW of B (10 = 1+2+3+4), each B.grad
    // row is the sum of the matching COLUMN of A (5 = 1+4).
    const { A, B } = graph2();
    A.matMul(B).sum().backward();
    expect(A.grad?.shape).toEqual([2, 3]);
    expect(Array.from(A.grad!.data)).toEqual([10, 26, 42, 10, 26, 42]);
    expect(B.grad?.shape).toEqual([3, 4]);
    expect(Array.from(B.grad!.data)).toEqual([5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9]);
  });

  it("reshape backward: grad has the original pre-reshape shape", () => {
    // GRAPH 2's A flattened to [6]: same six numbers, and the gradient comes
    // back wearing the ORIGINAL [2,3] label.
    const { A } = graph2();
    const flat = A.reshape([6]);
    expect(flat.data.shape).toEqual([6]);
    flat.sum().backward();
    expect(A.grad?.shape).toEqual([2, 3]);
    expect(Array.from(A.grad!.data)).toEqual([1, 1, 1, 1, 1, 1]);
  });

  it("transpose backward applies the inverse permutation", () => {
    // A 3-D permutation, because 2-D cannot catch the classic bug: for
    // [1,0] the inverse IS [1,0], so a wrong implementation passes every
    // 2-D test. Here axes [1,2,0] inverts to [2,0,1] — different arrays.
    const t = new TensorValue(
      createTensor(Array.from({ length: 24 }, (_, i) => i), [2, 3, 4]),
    );
    const W = new TensorValue(
      createTensor(Array.from({ length: 24 }, (_, i) => i + 1), [3, 4, 2]),
    );
    // L = sum(transpose(t) ⊙ W)  →  t.grad must be W carried back through
    // the INVERSE permutation: transpose(W, [2,0,1]). W's values are all
    // distinct, so applying the wrong permutation cannot match.
    t.transpose([1, 2, 0]).mul(W).sum().backward();
    const expected = transpose(W.data, [2, 0, 1]);
    expect(t.grad?.shape).toEqual([2, 3, 4]);
    expect(Array.from(t.grad!.data)).toEqual(Array.from(expected.data));
  });
});

describe("backward — the engine", () => {
  it("one sweep fills every gradient in GRAPH 1 — the section 2 table", () => {
    // The chapter's first end-to-end check: three gradients element-for-
    // element equal to Ch 08's scalars, and d summed down the broadcast.
    const { A, B, d } = graph1();
    const C = A.mul(B);
    const Z = C.add(d);
    const L = Z.sum();
    // Six nodes reachable, every node after its own inputs.
    expect(topoSortTensor(L)).toHaveLength(6);
    L.backward();
    // The seed: ∂L/∂L = 1.
    expect(L.grad?.data[0]).toBe(1);
    // The multiply routes each operand its sibling's values — the switch.
    expect(Array.from(A.grad!.data)).toEqual([-3, -3, -3, -3, -3, -3]);
    expect(Array.from(B.grad!.data)).toEqual([2, 2, 2, 2, 2, 2]);
    // The bias, summed over its two uses per entry.
    expect(Array.from(d.grad!.data)).toEqual([2, 2, 2]);
  });

  it("refuses a non-scalar root", () => {
    // Seeding a [2,3] node with ones would silently compute the gradient of
    // an implicit sum — the guard turns that surprise into an error.
    const Z = new TensorValue(createTensor([4, 4, 4, 4, 4, 4], [2, 3]));
    expect(() => Z.backward()).toThrow();
  });
});

describe("checkTensorGradient", () => {
  it("passes for add", () => {
    // The broadcast case, deliberately — it exercises sumToShape inside the
    // analytical path against a numerical referee that knows nothing of it.
    const C = new TensorValue(createTensor([-6, -6, -6, -6, -6, -6], [2, 3]));
    const d = new TensorValue(createTensor([10, 10, 10], [1, 3]));
    expect(checkTensorGradient((ins) => ins[0]!.add(ins[1]!), [C, d])).toBe(true);
  });

  it("passes for matMul", () => {
    // Non-square GRAPH 2 shapes: a wrong transpose cannot hide here.
    const { A, B } = graph2();
    expect(checkTensorGradient((ins) => ins[0]!.matMul(ins[1]!), [A, B])).toBe(true);
  });

  it("passes for mean", () => {
    // Axis mean: the 1/n scaling with n = axis length, verified numerically.
    const R = new TensorValue(createTensor([3, 1, 5, 4, 2, 0], [2, 3]));
    expect(checkTensorGradient((ins) => ins[0]!.mean(1), [R])).toBe(true);
  });
});

// ══════════════════════════════════════════════════════════════════════════
// CHAPTERS 18 AND 20 — matMul WITH LEADING AXES AND gather (Ch 18),
// SIX ELEMENTWISE OPS (Ch 20)
// Docs: docs/part-4-tokenizer-and-inputs/ch-18-token-embeddings.md
//       docs/part-4-tokenizer-and-inputs/ch-20-layernorm-dropout.md
//
// Every expected number below is one the docs compute; the gradient checks
// are the chapter's verification gate. Shapes in the N-D matMul fixtures are
// all different sizes ([2,3,4] @ [2,4,5]) so a transpose of the wrong axes
// cannot hide behind a square matrix.
// ══════════════════════════════════════════════════════════════════════════

/** Element-by-element comparison within EPSILON (or a looser `tol`). */
function expectAllClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tol = EPSILON,
): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) {
    expect(Math.abs(actual[i]! - expected[i]!)).toBeLessThan(tol);
  }
}

/**
 * The `index`-th matrix of a stack [..., m, k], counting through all the
 * leading axes in row-major order, returned as a plain 2-D Tensor [m, k].
 */
function matrixAt(t: Tensor, index: number): Tensor {
  const m = t.shape[t.ndim - 2]!;
  const k = t.shape[t.ndim - 1]!;
  return createTensor(Array.from(t.data.slice(index * m * k, (index + 1) * m * k)), [m, k]);
}

/**
 * `count` small integers from a repeating pattern: exact in floating point,
 * and uneven enough that a mixed-up axis gives different numbers.
 */
function pattern(count: number, step: number, period: number, shift: number): number[] {
  return Array.from({ length: count }, (_, i) => ((i * step) % period) - shift);
}

/** The doc's pair of stacks: entry 0 is GRAPH 2, entry 1 is new. */
function docStacks() {
  return {
    A: new TensorValue(createTensor([1, 2, 3, 4, 5, 6, 1, 0, 1, 0, 2, 0], [2, 2, 3])),
    B: new TensorValue(
      createTensor(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [2, 3, 4],
      ),
    ),
  };
}

/** Distinct-size fixtures: A [2,3,4], a stack B [2,4,5], a shared W [4,5]. */
function unevenStacks() {
  return {
    A: new TensorValue(createTensor(pattern(24, 3, 7, 3), [2, 3, 4])),
    B: new TensorValue(createTensor(pattern(40, 2, 5, 2), [2, 4, 5])),
    W: new TensorValue(createTensor(pattern(20, 3, 4, 1), [4, 5])),
  };
}

/**
 * A fixed, uneven upstream gradient. Multiplying an output by it before the
 * sum makes out.grad equal to these values instead of all ones, so a bug
 * that mixes batch entries or rows of out.grad cannot hide.
 */
function upstream(shape: number[]): TensorValue {
  // Fold the dimensions into one product: the number of elements.
  const size = shape.reduce((product, dim) => product * dim, 1);
  return new TensorValue(createTensor(pattern(size, 1, 4, 1.5), shape));
}

describe("TensorValue.matMul — leading (batch) axes (Ch 18)", () => {
  describe("forward", () => {
    it("a pair of stacks [2,3,4] @ [2,4,5] → [2,3,5]: entry b is the 2-D product of entry b", () => {
      const { A, B } = unevenStacks();
      const Z = A.matMul(B);
      // The leading axis is a list of independent problems; only the last
      // two axes take part in the multiply.
      expect(Z.data.shape).toEqual([2, 3, 5]);
      for (let b = 0; b < 2; b++) {
        // Each slice must equal Ch 04's plain 2-D matMul of the matching slices.
        expectAllClose(
          matrixAt(Z.data, b).data,
          matMul(matrixAt(A.data, b), matrixAt(B.data, b)).data,
        );
      }
    });

    it("the doc's stacks: entry 0 is Chapter 10's GRAPH 2 result, entry 1 is all 2s", () => {
      const { A, B } = docStacks();
      const Z = A.matMul(B);
      expect(Z.data.shape).toEqual([2, 2, 4]);
      // Entry 0: [1..6] @ [1..12] = Ch 10's [38 44 50 56; 83 98 113 128].
      // Entry 1: [[1,0,1],[0,2,0]] @ all-ones = every cell 1+0+1 = 0+2+0 = 2.
      expectAllClose(Z.data.data, [38, 44, 50, 56, 83, 98, 113, 128, 2, 2, 2, 2, 2, 2, 2, 2]);
    });

    it("a shared matrix [2,3,4] @ [4,5] → [2,3,5]: every entry is multiplied by the same W", () => {
      const { A, W } = unevenStacks();
      const Z = A.matMul(W);
      // A 2-D right-hand operand is shared across the batch (Linear's case).
      expect(Z.data.shape).toEqual([2, 3, 5]);
      for (let b = 0; b < 2; b++) {
        // Entry b is entry b of A times the one W.
        expectAllClose(matrixAt(Z.data, b).data, matMul(matrixAt(A.data, b), W.data).data);
      }
    });

    it("four axes, the attention-scores shape: [2,2,3,4] @ [2,2,4,3] → [2,2,3,3]", () => {
      // [batch, heads, seq, dHead] @ [batch, heads, dHead, seq] — Ch 23's shape.
      const Q = new TensorValue(createTensor(pattern(48, 5, 7, 3), [2, 2, 3, 4]));
      const Kt = new TensorValue(createTensor(pattern(48, 3, 5, 2), [2, 2, 4, 3]));
      const S = Q.matMul(Kt);
      // Two leading axes now: 2 × 2 = 4 independent 3×4 @ 4×3 products.
      expect(S.data.shape).toEqual([2, 2, 3, 3]);
      for (let index = 0; index < 4; index++) {
        expectAllClose(
          matrixAt(S.data, index).data,
          matMul(matrixAt(Q.data, index), matrixAt(Kt.data, index)).data,
        );
      }
    });

    it("the inner dimensions must still agree: [2,3,4] @ [5,6] throws", () => {
      // A contraction pairs A's last axis with B's second-to-last; 4 ≠ 5.
      const A = new TensorValue(createTensor(pattern(24, 3, 7, 3), [2, 3, 4]));
      const B = new TensorValue(createTensor(pattern(30, 2, 5, 2), [5, 6]));
      expect(() => A.matMul(B)).toThrow();
    });
  });

  describe("backward", () => {
    it("each entry's gradient is its own: entry 0 reproduces Chapter 10's [10,26,42] and 5/7/9", () => {
      const { A, B } = docStacks();
      A.matMul(B).sum().backward();
      // A.grad[b] = dZ[b] @ B[b]ᵀ. Entry 0 is GRAPH 2 exactly; entry 1 sums
      // the rows of an all-ones B: 4 per cell.
      expect(A.grad?.shape).toEqual([2, 2, 3]);
      expectAllClose(A.grad!.data, [10, 26, 42, 10, 26, 42, 4, 4, 4, 4, 4, 4]);
      // B.grad[b] = A[b]ᵀ @ dZ[b]: the column sums of A[b], copied along
      // each row — 5/7/9 for GRAPH 2, then 1/2/1 for [[1,0,1],[0,2,0]].
      expect(B.grad?.shape).toEqual([2, 3, 4]);
      expectAllClose(
        B.grad!.data,
        [5, 5, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1],
      );
    });

    it("gradients keep their parents' shapes: the transpose swaps only the last two axes", () => {
      const { A, B } = unevenStacks();
      A.matMul(B).mul(upstream([2, 3, 5])).sum().backward();
      // dA = dZ [2,3,5] @ Bᵀ [2,5,4] = [2,3,4];  dB = Aᵀ [2,4,3] @ dZ [2,3,5] = [2,4,5].
      // Reversing ALL axes instead would turn B [2,4,5] into [5,4,2].
      expect(A.grad?.shape).toEqual([2, 3, 4]);
      expect(B.grad?.shape).toEqual([2, 4, 5]);
    });

    it("a shared weight collects the SUM over the batch: rows of 6s, 9s, 10s = 5+1, 7+2, 9+1", () => {
      const A = docStacks().A;
      const W = new TensorValue(
        createTensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [3, 4]),
      );
      A.matMul(W).sum().backward();
      // W was used by both entries, so it receives both contributions:
      // entry 0's column sums of A (5,7,9) plus entry 1's (1,2,1).
      expect(W.grad?.shape).toEqual([3, 4]);
      expectAllClose(W.grad!.data, [6, 6, 6, 6, 9, 9, 9, 9, 10, 10, 10, 10]);
      // A.grad[b] = dZ[b] @ Wᵀ: the row sums of W, the same for both entries.
      expect(A.grad?.shape).toEqual([2, 2, 3]);
      expectAllClose(A.grad!.data, [10, 26, 42, 10, 26, 42, 10, 26, 42, 10, 26, 42]);
    });

    it("a shared weight's gradient equals the flattened 2-D one: [2,3,4] is six rows of 4", () => {
      // Route 1: the N-D call.
      const { A: stacked, W: shared } = unevenStacks();
      stacked.matMul(shared).mul(upstream([2, 3, 5])).sum().backward();

      // Route 2: flatten the leading axes and use the 2-D matMul of Ch 10.
      const { A: rows, W: plain } = unevenStacks();
      rows.reshape([6, 4]).matMul(plain).mul(upstream([6, 5])).sum().backward();

      // A matrix shared by every row cannot tell which axis a row came from,
      // so both routes must agree on W.grad, and on A.grad (in A's own shape).
      expectAllClose(shared.grad!.data, plain.grad!.data);
      expect(stacked.grad?.shape).toEqual([2, 3, 4]);
      expectAllClose(stacked.grad!.data, rows.grad!.data);
    });
  });

  describe("numerical gradient check", () => {
    it("passes for a pair of stacks [2,3,4] @ [2,4,5]", () => {
      const { A, B } = unevenStacks();
      const weights = upstream([2, 3, 5]);
      // Finite differences know nothing of transposes; they must agree.
      expect(
        checkTensorGradient((ins) => ins[0]!.matMul(ins[1]!).mul(weights), [A, B]),
      ).toBe(true);
    });

    it("passes for a shared matrix [2,3,4] @ [4,5]", () => {
      const { A, W } = unevenStacks();
      const weights = upstream([2, 3, 5]);
      // The sum over the batch in W.grad, checked against nudging W directly.
      expect(
        checkTensorGradient((ins) => ins[0]!.matMul(ins[1]!).mul(weights), [A, W]),
      ).toBe(true);
    });

    it("passes for four axes [2,2,3,4] @ [2,2,4,3]", () => {
      const Q = new TensorValue(createTensor(pattern(48, 5, 7, 3), [2, 2, 3, 4]));
      const Kt = new TensorValue(createTensor(pattern(48, 3, 5, 2), [2, 2, 4, 3]));
      const weights = upstream([2, 2, 3, 3]);
      expect(
        checkTensorGradient((ins) => ins[0]!.matMul(ins[1]!).mul(weights), [Q, Kt]),
      ).toBe(true);
    });

    it("passes for attention scores Q @ Kᵀ, with Kᵀ = K.transpose([0, 2, 1])", () => {
      // Ch 22's first line: Q [2,3,4] and K [2,3,4] give scores [2,3,3].
      const Q = new TensorValue(createTensor(pattern(24, 3, 7, 3), [2, 3, 4]));
      const K = new TensorValue(createTensor(pattern(24, 5, 6, 2), [2, 3, 4]));
      const weights = upstream([2, 3, 3]);
      // K's gradient flows back through matMul AND through the transpose.
      expect(
        checkTensorGradient(
          (ins) => ins[0]!.matMul(ins[1]!.transpose([0, 2, 1])).mul(weights),
          [Q, K],
        ),
      ).toBe(true);
    });
  });
});

describe("TensorValue.sub (Ch 20)", () => {
  it("forward is a − b, element by element: [5, 3] − [2, 7] = [3, −4]", () => {
    const a = new TensorValue(createTensor([5, 3], [2]));
    const b = new TensorValue(createTensor([2, 7], [2]));
    expectAllClose(a.sub(b).data.data, [3, -4]);
  });

  it("routes the gradient: +1 to the left operand, −1 to the right", () => {
    const a = new TensorValue(createTensor([5, 3], [2]));
    const b = new TensorValue(createTensor([2, 7], [2]));
    a.sub(b).sum().backward();
    // ∂(a − b)/∂a = 1
    expectAllClose(a.grad!.data, [1, 1]);
    // ∂(a − b)/∂b = −1
    expectAllClose(b.grad!.data, [-1, -1]);
  });

  it("a broadcast operand collects its gradient summed back to its own shape", () => {
    // A row mean [2,1] taken away from every entry of its row (LayerNorm's centring).
    const x = new TensorValue(createTensor([1, 2, 3, 4, 6, 8], [2, 3]));
    const m = new TensorValue(createTensor([2, 6], [2, 1]));
    const centred = x.sub(m);
    expectAllClose(centred.data.data, [-1, 0, 1, -2, 0, 2]);
    centred.sum().backward();
    // Each m was used three times, each time with −1: sumToShape gives −3.
    expect(m.grad?.shape).toEqual([2, 1]);
    expectAllClose(m.grad!.data, [-3, -3]);
    expectAllClose(x.grad!.data, [1, 1, 1, 1, 1, 1]);
  });

  it("x − x has zero gradient: the +1 and the −1 land on the same node and cancel", () => {
    const x = new TensorValue(createTensor([1, 2, 3], [3]));
    x.sub(x).sum().backward();
    // Both contributions accumulate into x: 1 + (−1) = 0.
    expectAllClose(x.grad!.data, [0, 0, 0]);
  });

  it("numerical gradient check passes, including the broadcast case", () => {
    const x = new TensorValue(createTensor([1, 2, 3, 4, 6, 8], [2, 3]));
    const m = new TensorValue(createTensor([2, 6], [2, 1]));
    const weights = upstream([2, 3]);
    expect(checkTensorGradient((ins) => ins[0]!.sub(ins[1]!).mul(weights), [x, m])).toBe(true);
  });
});

describe("TensorValue.div (Ch 20)", () => {
  it("forward is a / b, element by element: [6, 1] / [3, 4] = [2, 0.25]", () => {
    const a = new TensorValue(createTensor([6, 1], [2]));
    const b = new TensorValue(createTensor([3, 4], [2]));
    expectAllClose(a.div(b).data.data, [2, 0.25]);
  });

  it("the quotient rule: a.grad = 1/b, b.grad = −a/b²", () => {
    const a = new TensorValue(createTensor([6, 1], [2]));
    const b = new TensorValue(createTensor([3, 4], [2]));
    a.div(b).sum().backward();
    // ∂(a/b)/∂a = 1/b = [1/3, 1/4]
    expectAllClose(a.grad!.data, [1 / 3, 0.25]);
    // ∂(a/b)/∂b = −a/b² = [−6/9, −1/16] — the numerator stays, the divisor is squared.
    expectAllClose(b.grad!.data, [-6 / 9, -1 / 16]);
  });

  it("a broadcast divisor collects its gradient summed over its row", () => {
    // Each row of [2,2] divided by its own scale [2,1] (LayerNorm's ÷ std).
    const a = new TensorValue(createTensor([2, 4, 6, 8], [2, 2]));
    const s = new TensorValue(createTensor([2, 4], [2, 1]));
    const scaled = a.div(s);
    expectAllClose(scaled.data.data, [1, 2, 1.5, 2]);
    scaled.sum().backward();
    // s.grad = −Σ a / s² per row: −(2+4)/4 = −1.5 and −(6+8)/16 = −0.875.
    expect(s.grad?.shape).toEqual([2, 1]);
    expectAllClose(s.grad!.data, [-1.5, -0.875]);
    // a.grad = 1/s, copied across each row.
    expectAllClose(a.grad!.data, [0.5, 0.5, 0.25, 0.25]);
  });

  it("x / x has zero gradient: 1/x and −x/x² cancel", () => {
    const x = new TensorValue(createTensor([2, 5], [2]));
    x.div(x).sum().backward();
    // x/x is the constant 1, so nudging x changes nothing.
    expectAllClose(x.grad!.data, [0, 0]);
  });

  it("numerical gradient check passes, including the broadcast case", () => {
    const a = new TensorValue(createTensor([2, 4, 6, 8], [2, 2]));
    const s = new TensorValue(createTensor([2, 4], [2, 1]));
    const weights = upstream([2, 2]);
    expect(checkTensorGradient((ins) => ins[0]!.div(ins[1]!).mul(weights), [a, s])).toBe(true);
  });
});

describe("TensorValue.exp (Ch 20)", () => {
  it("forward is eˣ: [0, 1, 2] → [1, e, e²]", () => {
    const x = new TensorValue(createTensor([0, 1, 2], [3]));
    expectAllClose(x.exp().data.data, [1, Math.E, Math.E * Math.E]);
  });

  it("is its own derivative: x.grad equals the forward output", () => {
    const x = new TensorValue(createTensor([0, 1, 2], [3]));
    const y = x.exp();
    y.sum().backward();
    // d(eˣ)/dx = eˣ — the number the forward pass already computed.
    expectAllClose(x.grad!.data, y.data.data);
  });

  it("numerical gradient check passes", () => {
    const x = new TensorValue(createTensor([-1, 0, 0.5, 1.5], [4]));
    expect(checkTensorGradient((ins) => ins[0]!.exp(), [x])).toBe(true);
  });
});

describe("TensorValue.log (Ch 20)", () => {
  it("forward is ln x: [1, 2, 4] → [0, 0.693147, 1.386294]", () => {
    const x = new TensorValue(createTensor([1, 2, 4], [3]));
    expectAllClose(x.log().data.data, [0, Math.LN2, 2 * Math.LN2]);
  });

  it("gradient is 1/x, read from the INPUT: [1, 0.5, 0.25]", () => {
    const x = new TensorValue(createTensor([1, 2, 4], [3]));
    x.log().sum().backward();
    // d(ln x)/dx = 1/x — the input 4 gives 0.25; the output 1.386 is not used.
    expectAllClose(x.grad!.data, [1, 0.5, 0.25]);
  });

  it("log undoes exp: the gradient of log(exp(x)) is exactly 1", () => {
    const x = new TensorValue(createTensor([-1, 0.5, 2], [3]));
    x.exp().log().sum().backward();
    // Chain rule: (1/eˣ) · eˣ = 1 at every x.
    expectAllClose(x.grad!.data, [1, 1, 1]);
  });

  it("numerical gradient check passes", () => {
    const x = new TensorValue(createTensor([0.5, 1.5, 3], [3]));
    expect(checkTensorGradient((ins) => ins[0]!.log(), [x])).toBe(true);
  });
});

describe("TensorValue.sqrt (Ch 20)", () => {
  it("forward is √x: [1, 4, 9] → [1, 2, 3]", () => {
    const x = new TensorValue(createTensor([1, 4, 9], [3]));
    expectAllClose(x.sqrt().data.data, [1, 2, 3]);
  });

  it("gradient is 1/(2√x): [0.5, 0.25, 0.166667]", () => {
    const x = new TensorValue(createTensor([1, 4, 9], [3]));
    x.sqrt().sum().backward();
    // 1/(2·1), 1/(2·2), 1/(2·3) — the output, doubled, in the denominator.
    expectAllClose(x.grad!.data, [0.5, 0.25, 1 / 6]);
  });

  it("numerical gradient check passes", () => {
    const x = new TensorValue(createTensor([0.25, 2, 5], [3]));
    expect(checkTensorGradient((ins) => ins[0]!.sqrt(), [x])).toBe(true);
  });
});

describe("TensorValue.pow (Ch 20)", () => {
  it("forward raises every element to n: [1,2,3]² = [1,4,9] and [1,2,3]³ = [1,8,27]", () => {
    const x = new TensorValue(createTensor([1, 2, 3], [3]));
    expectAllClose(x.pow(2).data.data, [1, 4, 9]);
    expectAllClose(x.pow(3).data.data, [1, 8, 27]);
  });

  it("the power rule n·x^(n−1): pow(2) gives [2,4,6], pow(3) gives [3,12,27]", () => {
    const squared = new TensorValue(createTensor([1, 2, 3], [3]));
    squared.pow(2).sum().backward();
    // 2x — at x = 2 and 3 an exponent of n instead of n−1 would show.
    expectAllClose(squared.grad!.data, [2, 4, 6]);

    const cubed = new TensorValue(createTensor([1, 2, 3], [3]));
    cubed.pow(3).sum().backward();
    // 3x²
    expectAllClose(cubed.grad!.data, [3, 12, 27]);
  });

  it("pow(2) has the same gradient as x.mul(x): two routes, one derivative", () => {
    const viaPow = new TensorValue(createTensor([1.5, -2, 3], [3]));
    viaPow.pow(2).sum().backward();
    const viaMul = new TensorValue(createTensor([1.5, -2, 3], [3]));
    viaMul.mul(viaMul).sum().backward();
    // One accumulation of 2x versus two accumulations of x — Ch 08's cross-check.
    expectAllClose(viaPow.grad!.data, viaMul.grad!.data);
  });

  it("pow(−1) gives −1/x²: [−1, −0.25, −0.111111]", () => {
    const x = new TensorValue(createTensor([1, 2, 3], [3]));
    x.pow(-1).sum().backward();
    // (−1)·x^(−2)
    expectAllClose(x.grad!.data, [-1, -0.25, -1 / 9]);
  });

  it("pow(0.5) agrees with sqrt, in value and in gradient", () => {
    const viaPow = new TensorValue(createTensor([1, 2, 3], [3]));
    const viaSqrt = new TensorValue(createTensor([1, 2, 3], [3]));
    const a = viaPow.pow(0.5);
    const b = viaSqrt.sqrt();
    // x^0.5 is √x ...
    expectAllClose(a.data.data, b.data.data);
    a.sum().backward();
    b.sum().backward();
    // ... so 0.5·x^(−0.5) must equal 1/(2√x).
    expectAllClose(viaPow.grad!.data, viaSqrt.grad!.data);
  });

  it("the exponent is a constant of the graph: the only parent is the base", () => {
    const x = new TensorValue(createTensor([1, 2, 3], [3]));
    const y = x.pow(2);
    // n is a plain number — no node, no gradient.
    expect(y._inputs).toHaveLength(1);
    expect(y._inputs[0]).toBe(x);
  });

  it("numerical gradient check passes for pow(3) and pow(−1)", () => {
    const x = new TensorValue(createTensor([0.5, 1.5, 2], [3]));
    expect(checkTensorGradient((ins) => ins[0]!.pow(3), [x])).toBe(true);
    expect(checkTensorGradient((ins) => ins[0]!.pow(-1), [x])).toBe(true);
  });
});

describe("TensorValue.gather — the embedding lookup (Ch 18)", () => {
  /** A five-word table, two numbers each; row r reads [r.1, r.2]. */
  const docTable = () =>
    new TensorValue(createTensor([0.1, 0.2, 1.1, 1.2, 2.1, 2.2, 3.1, 3.2, 4.1, 4.2], [5, 2]));
  //                              the       cat       sat       on        mat

  /** "the cat sat" and "the mat sat" as ids [2,3]. */
  const docIds = () => createTensor([0, 1, 2, 0, 4, 2], [2, 3]);

  /** An uneven upstream gradient, one [2]-row per token position. */
  const docUpstream = () =>
    new TensorValue(createTensor([1, 0, 0, 1, 2, 2, 3, 1, 1, 1, 0, 4], [2, 3, 2]));

  it("copies row ids[p] for every position p: the, cat, sat, the, mat, sat", () => {
    const out = docTable().gather(docIds());
    // No arithmetic, only copies: row 0, 1, 2, then 0, 4, 2.
    expectAllClose(
      out.data.data,
      [0.1, 0.2, 1.1, 1.2, 2.1, 2.2, 0.1, 0.2, 4.1, 4.2, 2.1, 2.2],
    );
  });

  it("output shape is [...ids.shape, d]: ids [2,3] → [2,3,2], ids [4] → [4,2]", () => {
    // [batch, seq] ids become [batch, seq, dModel] vectors — Ch 18's shape.
    expect(docTable().gather(docIds()).data.shape).toEqual([2, 3, 2]);
    expect(docTable().gather(createTensor([3, 3, 0, 1], [4])).data.shape).toEqual([4, 2]);
  });

  it("the same id gives the same vector wherever it appears", () => {
    const out = docTable().gather(createTensor([2, 0, 2], [3])).data.data;
    // Positions 0 and 2 both hold id 2 ("sat").
    expectAllClose(out.slice(0, 2), out.slice(4, 6));
  });

  it("the ids are labels, not inputs: the only parent is the table", () => {
    const table = docTable();
    const out = table.gather(docIds());
    // There is no "nudge cat by 0.001": no gradient can flow to an id.
    expect(out._inputs).toHaveLength(1);
    expect(out._inputs[0]).toBe(table);
  });

  it("scatter-add: a row picked twice receives the SUM of both gradients", () => {
    const table = docTable();
    table.gather(docIds()).mul(docUpstream()).sum().backward();
    // the: [1,0] + [3,1] = [4,1]     cat: [0,1]     sat: [2,2] + [0,4] = [2,6]
    // on: never picked → [0,0]       mat: [1,1]
    expect(table.grad?.shape).toEqual([5, 2]);
    expectAllClose(table.grad!.data, [4, 1, 0, 1, 2, 6, 0, 0, 1, 1]);
  });

  it("a row never picked receives zeros, and table.grad keeps the table's full shape", () => {
    const table = docTable();
    table.gather(createTensor([1, 1], [2])).sum().backward();
    // Only "cat" was used (twice: 1 + 1 = 2); the other four rows are zero.
    expect(table.grad?.shape).toEqual([5, 2]);
    expectAllClose(table.grad!.data, [0, 0, 2, 2, 0, 0, 0, 0, 0, 0]);
  });

  it("equals the one-hot matmul, in value and gradient: gather(ids) = onehot(ids) @ table", () => {
    const ids = [0, 1, 2, 0, 4, 2];
    const oneHot = new Array<number>(6 * 5).fill(0);
    ids.forEach((id, position) => {
      oneHot[position * 5 + id] = 1;
    });
    const weights = new TensorValue(createTensor([1, 0, 0, 1, 2, 2, 3, 1, 1, 1, 0, 4], [6, 2]));

    const viaGather = docTable();
    const picked = viaGather.gather(createTensor(ids, [6]));
    const viaMatMul = docTable();
    const multiplied = new TensorValue(createTensor(oneHot, [6, 5])).matMul(viaMatMul);

    // Row p of onehot has a single 1, at column ids[p]: it selects that row.
    expectAllClose(picked.data.data, multiplied.data.data);
    picked.mul(weights).sum().backward();
    multiplied.mul(weights).sum().backward();
    // Ch 10's dB = Aᵀ @ dZ with A = onehot IS the scatter-add.
    expectAllClose(viaGather.grad!.data, viaMatMul.grad!.data);
  });

  it("an id outside [0, rows) throws instead of reading past the table", () => {
    // Five rows: 5 and −1 are not row numbers. Reading them would give
    // undefined → NaN, silently, far from the cause.
    expect(() => docTable().gather(createTensor([5], [1]))).toThrow(/out of range/i);
    expect(() => docTable().gather(createTensor([-1], [1]))).toThrow(/out of range/i);
  });

  it("numerical gradient check passes", () => {
    const ids = docIds();
    const weights = docUpstream();
    expect(checkTensorGradient((ins) => ins[0]!.gather(ids).mul(weights), [docTable()])).toBe(true);
  });
});
