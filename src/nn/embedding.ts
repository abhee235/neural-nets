/**
 * CHAPTER 18: Token Embeddings
 * ════════════════════════════════════════
 * Part 4 of 6: Language Model Inputs
 *
 * WHAT WE'RE BUILDING:  Embedding — a learned [vocabSize, dModel] table whose
 *                       forward pass copies one row per token id.
 * WHY IT MATTERS:       Ch 17 produced integers, and an integer is a name, not
 *                       a quantity. Feeding id 22 raw would claim "lowe" is
 *                       1.375x "low". This is where an id becomes a vector the
 *                       network can actually learn from.
 * WHAT THIS UNLOCKS:    → Ch 19 (Positional Encoding) — adds a "where" signal
 *                       on top of these vectors, which carry only "what".
 *
 * REFERENCE: docs/part-4-tokenizer-and-inputs/ch-18-token-embeddings.md
 *
 * ── WHY A LOOKUP IS THE RIGHT ANSWER ────────────────────────────────────────
 * The honest way to feed a label to a network is one-hot: a vector of
 * vocabSize numbers, all zero but one. Push that through a weight matrix W of
 * shape [vocabSize, dModel] and watch what survives:
 *
 *     onehot(4) @ W       every row but row 4 is multiplied by 0
 *                          ->  -0.10   0.00   0.10   0.20
 *          W[4]            ->  -0.10   0.00   0.10   0.20      identical
 *
 * So the multiply computes nothing. At [23, 4] it burns 92 multiplications to
 * fetch 4 numbers; at GPT-2's [50257, 768] it would burn 38,597,376 to fetch
 * 768. Skip it and read the row.
 *
 * One-hot is therefore never built. It is the ARGUMENT for the lookup, and
 * once the argument is made it disappears.
 *
 * ── WHAT THE TABLE IS ───────────────────────────────────────────────────────
 * W is not a fixed table someone wrote down — it is the weight matrix of the
 * layer we just decided not to multiply by, and it is trained like any other.
 * Rows start random (nothing is similar to anything), and gradient descent
 * pulls together the rows of tokens that keep appearing in similar contexts.
 * Nobody defines "similar"; it falls out of lowering the loss.
 */
import { mulScalar, randn, type Tensor } from "../tensor/index.ts";
import { TensorValue } from "../autograd/grad.ts";

/**
 * A learned lookup table mapping token ids to dense vectors.
 *
 *     ids  [batch, seq]           →   output  [batch, seq, dModel]
 *
 * Ch 17's "low lower" tokenizes to [16, 4, 22, 11], so with dModel 4:
 *
 *     ids     [1, 4]              →   output  [1, 4, 4]
 *
 * This is usually the single largest parameter in a language model: GPT-2's
 * table is 50257 x 768 = 38,597,376 numbers, about 31% of the whole model.
 */
export class Embedding {
  /**
   * The table. ONE TensorValue, not vocabSize separate ones — the optimizer
   * updates leaves, and this whole matrix is a single leaf.
   */
  readonly weight: TensorValue;
  readonly vocabSize: number;
  readonly dModel: number;

  /**
   * Build the table from small random numbers.
   *
   * ── WHY 0.02, AND WHY Ch 13'S ARGUMENT DOES NOT APPLY ─────────────────────
   * Ch 13 derived its scale by counting: a Linear output cell is a sum of
   * inputDim products, so the variance of that sum grows with inputDim, so
   * divide by its square root. Here NOTHING IS SUMMED — a lookup copies one
   * row — so there is no fan-in to tame and no such derivation to reuse.
   *
   * The scale is chosen instead for size relative to what gets added next.
   * Measured at dModel = 16:
   *
   *     std 0.0200   the standard choice    mean row length  0.079
   *     std 0.3536   Ch 13's he init        mean row length  1.370
   *     std 1.0000   unscaled randn         mean row length  3.971
   *
   * Use `mulScalar(randn([vocabSize, dModel]), 0.02)` — the same constant as
   * Linear's "normal" option — then wrap ONCE, the way Linear does. Scale the
   * raw Tensor first; wrapping twice creates a dead graph node.
   */
  constructor(vocabSize: number, dModel: number) {
    this.vocabSize = vocabSize;                      // 23 for Ch 17's vocabulary
    this.dModel = dModel;                            // 4 in the chapter, 768 in GPT-2
    // randn gives std 1; x0.02 puts a dModel=16 row at length ~0.08, small
    // enough that no token shouts over the others at step 0.
    // Scale the RAW tensor, then wrap ONCE — this wrapped node is the leaf the
    // optimizer updates, exactly as in Linear. Wrapping twice makes a dead node.
    this.weight = new TensorValue(mulScalar(randn([vocabSize, dModel]), 0.02));
  }

  /**
   * Copy one table row per token id.
   *
   * ── WORKED TRACE ─────────────────────────────────────────────────────────
   *
   *     forward(ids = [16, 4, 22, 11], shape [1, 4]),  dModel 4
   *
   *       id 16  ->  row 16 of the table   -0.006  0.006  0.019  0.026
   *       id  4  ->  row  4                -0.028  0.006  0.041  0.023
   *       id 22  ->  row 22                -0.003 -0.026  0.006  0.009
   *       id 11  ->  row 11                 0.000 -0.024  0.008 -0.010
   *
   *                          output shape [1, 4, 4]
   *
   * The output shape is `[...ids.shape, dModel]` — whatever the ids were, plus
   * one axis. A flat [4] of ids gives [4, dModel]; a [2, 3] batch gives
   * [2, 3, dModel]. Do not hard-code two leading axes.
   *
   * NO ARITHMETIC HAPPENS HERE. Every number in the output is a copy.
   *
   * ── THE IDS ARE FLOATS ───────────────────────────────────────────────────
   * Tensor holds a Float64Array, so `ids.data[i]` is a number, not an integer
   * type. Ch 16 flagged this and left it for this chapter. Doubles hold every
   * integer up to 2^53 exactly, so an id arrives as 16.0 and is usable as is.
   * An id like 16.7, or one outside [0, vocabSize), means something upstream
   * broke: `gather` throws "out of range" instead of guessing a row.
   *
   * ── THE LOOKUP IS A GRAPH OPERATION: TensorValue.gather ──────────────────
   * The copy and its backward live in grad.ts as `TensorValue.gather`, next to
   * every other backward rule, so this method is one call. What is new in the
   * backward is that the DATA decides where the gradient lands. relu's
   * gradient has the input's shape and stays put; this one is
   * [batch, seq, dModel] and has to reach a [vocabSize, dModel] table, at rows
   * named by the ids — a SCATTER-ADD:
   *
   *     ids [2, 5, 2] on a [6, 3] table, upstream gradient all ones:
   *
   *       row 0   0  0  0     never looked up -> stays zero
   *       row 1   0  0  0
   *       row 2   2  2  2     looked up TWICE, so the two gradients ADD
   *       row 3   0  0  0
   *       row 4   0  0  0
   *       row 5   1  1  1     looked up once
   *
   * Row 2 is the whole point. Assigning instead of adding would leave it at 1
   * and silently train it on one occurrence instead of two. Nothing throws.
   *
   * Living in grad.ts also lets the gradient go through `accumulate`, which
   * builds a fresh tensor. Adding into `this.weight.grad` in place would also
   * change any other node whose gradient tensor is that same object — the
   * case the moment the table is used twice (weight tying, Ch 30).
   */
  forward(ids: Tensor): TensorValue {
    // ids [1, 4] = [16, 4, 22, 11]  →  rows 16, 4, 22, 11 of the table, [1, 4, 4]
    return this.weight.gather(ids);
  }

  /**
   * The table is the only parameter, so this is a one-element list.
   *
   * Ch 30's GPT also projects back OUT to vocabSize at the end, through its
   * own `lmHead: Linear`. Some models make that the same matrix as this one
   * ("weight tying"), which saves vocabSize x dModel parameters. This course
   * keeps them separate.
   */
  parameters(): TensorValue[] {
    return [this.weight];                            // one leaf, shape [vocabSize, dModel]
  }
}
