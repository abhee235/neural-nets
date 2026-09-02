# Chapter 18: Token Embeddings

> **Part 4 of 6 — Language Model Inputs**
>
> Source: [`src/nn/embedding.ts`](../../src/nn/embedding.ts)
>
> Tests: [`src/nn/embedding.test.ts`](../../src/nn/embedding.test.ts)
>
> Exercise: [`exercises/ch-18-embeddings.ts`](../../exercises/ch-18-embeddings.ts)

---

# An ID is a name, not a number

Chapter 17 ended with a sentence turned into integers:

```text
"low lower"   →   [16, 4, 22, 11]
```

Those four numbers are the model's entire input. So the obvious thing to try is to feed them in as they are — four numbers, straight into a `Linear` layer.

Look at what that would claim. Token 22 is `lowe` and token 16 is `low`, so feeding the raw ids says `lowe` is **1.375 times** `low`. It says token 4 — a space — is a quarter of the size of `low`, and that `r` at 11 sits neatly between them. None of that is true. The tokenizer handed out those numbers in the order it happened to learn merges, and Chapter 17 was explicit that the order is an artefact of counting, not of meaning.

There is a second problem, quieter but worse. One number gives the model exactly **one dial per token**. Any two tokens can only differ by being bigger or smaller. There is nowhere to record that `low` and `lower` share a stem while `low` and `r` do not — that needs at least two independent directions, and a single number has one.

So we need a representation that carries no false ordering and has room for more than one kind of difference.

---

# First attempt: give every token its own axis

The standard fix for "these numbers are labels, not quantities" is **one-hot encoding**. Instead of the number 16, hand over a vector of `vocabSize` numbers that is all zeros except a single 1 in position 16.

```text
  id 16  →  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0]
  id  4  →  [0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
```

No ordering is implied any more. Position 16 is not "more" than position 4; they are different axes. That fixes the first problem completely.

It does not fix the second one, and it is worth seeing exactly why. Measure the distance between any two of these vectors. Each differs from the other in precisely two places — one where the first has its 1, one where the second does — so the distance is always the square root of two:

```text
  distance( onehot(4),  onehot(16) )  =  1.414214
  distance( onehot(16), onehot(22) )  =  1.414214
  distance( onehot(4),  onehot(22) )  =  1.414214
```

Every token is exactly as far from every other token. **One-hot cannot express that two tokens are alike**, because in one-hot no two tokens are more alike than any other pair. And it is enormous: 23 numbers here to say "token 16", and 50,257 numbers at GPT-2's vocabulary size, of which 50,256 are zero.

---

# Feed the one-hot into a layer and watch what happens

We are not going to stop at one-hot — it is the input to a layer, not the answer. So put it through the only layer we have, a matrix multiply against a weight table `W` of shape `[vocabSize, dModel]`.

<div align="center">
  <img src="../assets/ch-18/onehot-is-lookup.svg" alt="A diagram showing a one-hot row vector multiplied by a six-row, four-column embedding table W. The one-hot column on the left holds a 1 in position two and zeros everywhere else, drawn as an amber box for the 1 and faint grey boxes for the zeros. Beside each zero, the corresponding row of W is drawn in faint grey with the note times zero, all zero, discarded. Beside the 1, row two of W is drawn in bold red boxes holding minus 0.20, minus 0.10, 0.00 and 0.10, with the note times one, survives. Below the grid, an equals sign leads to a result row in amber holding exactly those same four numbers, minus 0.20, minus 0.10, 0.00 and 0.10, labelled which is exactly W row two. A footer reads: so the multiply can be skipped entirely, copy row two and be done." />
</div>

*Figure 1: five of the six rows are multiplied by zero. Only the row the one-hot points at survives.*

Every output number is a sum over the whole vocabulary, one term per row of `W`. But the one-hot is zero in every position but one, so every one of those terms is zero except a single row — and a sum of zeros plus one row is just that row.

```text
  onehot(2) @ W   =   -0.20  -0.10   0.00   0.10
         W[2]     =   -0.20  -0.10   0.00   0.10      identical
```

**The multiply does no work.** With a `[23, 4]` table it performs 92 multiplications to retrieve 4 numbers it could have copied. At GPT-2's size it would do 38,597,376 multiplications to fetch 768 numbers.

So do not build the one-hot and do not do the multiply. Go straight to the row:

```text
  embedding of token i   =   row i of W
```

That is the entire forward pass. One-hot was never something to compute — it was the argument for why a lookup is the right thing, and having made the argument, it disappears.

---

# The rows are learned, which is where similarity comes from

Notice what `W` is. It is not a fixed table someone wrote down; it is the weight matrix of the layer we just decided not to multiply by. It starts as random numbers and it is trained, exactly like the weights in Chapter 13's `Linear`.

That is what fixes the second problem. At initialisation the rows are random, so nothing is similar to anything — the same situation as one-hot. But every training step nudges the rows that were used, and a token that keeps turning up where another token turns up keeps getting nudged the same way. Over many steps, rows for tokens that appear in similar contexts drift together.

Nobody defines "similar". Nobody writes down that `low` and `lower` are related. The rows move because moving them lowers the loss, and the structure appears as a side effect. This is why an embedding table trained on enough text has the property people find surprising — that directions in it turn out to mean something.

Two things follow. The table has `vocabSize × dModel` numbers, all of them learnable, and it is usually the largest single parameter in a language model. And `dModel` is a free choice: it is how many independent ways two tokens are allowed to differ.

---

# The shapes

Chapter 16's `encodeBatch` produces ids of shape `[batch, seq]`. Each id is replaced by a row of length `dModel`, so the output has one more axis than the input.

<div align="center">
  <img src="../assets/ch-18/table-to-sequence.svg" alt="A diagram of the embedding forward pass on the sentence low lower from Chapter 17, which tokenizes to ids 16, 4, 22 and 11. On the left is the embedding table W of shape 23 by 4, drawn as rows of four numbers each. Most rows are faint grey; the four rows numbered 4, 11, 16 and 22 are drawn in bold red with amber row-number labels, and ellipses stand in for the rows not shown. In the middle, the ids strip shows four amber boxes holding 16, 4, 22 and 11, labelled ids with shape 1 by 4, with the tokens low, space, lowe and r written underneath. An arrow points right to the output on the right-hand side, labelled output with shape 1 by 4 by 4, showing four rows of four numbers each, one per id, in red boxes with the id label beside each row. A footer reads: the ids keep their shape and gain one axis, 1 by 4 becomes 1 by 4 by 4, and nothing is computed, the numbers on the right are copies of the numbers on the left." />
</div>

*Figure 2: `[1, 4]` ids in, `[1, 4, 4]` out. Every number on the right is a copy of a number on the left.*

```text
  ids     [batch, seq]              →   output   [batch, seq, dModel]
  ids     [1, 4]                    →   output   [1, 4, 4]
```

One detail from Chapter 16 comes due here. `Tensor` holds a `Float64Array`, so the ids arrive as **floating-point numbers** even though they are indices. Chapter 16 flagged this and said Chapter 18 would have to deal with it: truncate the value before using it to index, and do not assume `ids.data[i]` is already an integer.

---

# Backward: the ids decide where the gradient goes

The forward pass copies rows. The backward pass has to send each output row's gradient back to the row it was copied from — and this is the genuinely new part of the chapter.

Chapter 11's activations already build custom nodes by hand, setting `_inputs` and `_backward` themselves, so that machinery is familiar. What is new is *where* the gradient lands. In `relu` the gradient has the same shape as the input and stays put. Here the output is `[batch, seq, dModel]` and the gradient has to reach a `[vocabSize, dModel]` table, and **which rows it reaches is decided by the data** — by the ids that happened to be in this batch.

<div align="center">
  <img src="../assets/ch-18/scatter-add.svg" alt="A four-frame animation of the embedding backward pass for ids 2, 5 and 2 on a six-row, three-column gradient table, with an upstream gradient of all ones. The first frame is headed before backward, weight dot grad is all zeros, and shows all six rows holding 0.00 in faint grey. The second frame is headed output position 0 came from id 2, add one one one into row 2, and row 2 turns red holding 1.00, 1.00, 1.00 with the note used once. The third frame is headed output position 1 came from id 5, and row 5 turns red holding 1.00, 1.00, 1.00, while row 2 stays amber. The fourth frame is headed output position 2 came from id 2 again, and row 2 turns red holding 2.00, 2.00, 2.00 with the note used twice so the two gradients add. Rows 0, 1, 3 and 4 stay grey at 0.00 throughout, marked never looked up, stays zero. A footer reads: a row nobody looked up gets no gradient at all so the optimizer leaves it alone, and this is why the backward pass is a scatter-add and not a scatter-assign." />
</div>

*Figure 3: forward gathers rows; backward scatters them back and adds.*

Three properties fall out of that figure, and all three matter.

**Rows that were not used get no gradient.** Rows 0, 1, 3 and 4 stay at zero because no id pointed at them. When the optimizer runs, those rows do not move. In a real vocabulary most rows are untouched by most batches — a token that does not appear in this batch simply does not learn from it.

**A row used twice accumulates twice.** Id 2 appears at output positions 0 and 2, and row 2 ends at `2.00`, not `1.00`. This is the reason the operation is a scatter-**add** rather than a scatter-assign: overwriting would silently throw away the first contribution and the row would learn from one occurrence instead of both. Nothing errors if you get this wrong. Training just gets quietly worse.

**Every position contributes independently.** There is no interaction between positions in the backward pass, just as there was none in the forward pass. Each output row came from exactly one table row, so each gradient goes back to exactly one table row.

---

# How big this table is

The table is `vocabSize × dModel` numbers, and both factors were chosen elsewhere. Chapter 17 chose `vocabSize` when it picked how many merges to learn; `dModel` is chosen here.

```text
  Ch 17's BPE vocabulary, dModel 16      23 × 16  =         368 parameters
  GPT-2                                50257 × 768 = 38,597,376 parameters
```

That second number is about 31% of GPT-2's roughly 124 million parameters — nearly a third of the model, spent before a single layer of attention exists. This is the other half of Chapter 17's trade-off, seen from this side: a bigger vocabulary buys shorter sequences, and pays for them here, one row at a time.

It is worth knowing that the table shows up twice in a full language model. Chapter 30's GPT ends by projecting back out to one score per vocabulary entry, which is another `dModel × vocabSize` matrix. Some models make those two matrices the same object — **weight tying** — which saves the whole `vocabSize × dModel` cost and often helps accuracy. This course keeps them separate: Chapter 30's `lmHead` is its own `Linear`. Tying is a change you could make later, not something the code does now.

---

# Choosing the initial values

Chapter 13 derived its initialisation from a counting argument: a `Linear` output cell is a sum of `inputDim` products, so the variance of that sum grows with `inputDim`, so divide by the square root of it. That argument does not transfer here, because **nothing is summed**. An embedding lookup copies one row. There is no fan-in to tame.

So the scale is chosen for a different reason: how large the row should be relative to what gets added to it next. Measured on a `dModel` of 16:

```text
  std 0.0200   the standard choice      mean row length  0.079
  std 0.3536   Ch 13's he init          mean row length  1.370
  std 1.0000   unscaled randn           mean row length  3.971
```

The convention is a normal distribution with a standard deviation of `0.02`, which is what `Linear`'s `"normal"` option already uses. It keeps rows small so that early in training no token's embedding shouts over the others, and so the signal Chapter 19 is about to add on top is not drowned.

One honest caveat, because the numbers say so. That `0.02` is a convention tuned for large models. At `dModel` 768 an embedding row starts at length 0.554 against a positional row of about 19.60 — which is exactly why Chapter 19 multiplies the embedding by the square root of `dModel` before adding, bringing it to 15.36 and into the same range. At our `dModel` of 16 the same scaling gives 0.32 against 2.83, so the two are still not balanced. Nothing breaks, but do not expect the ratio that a full-size model gets.

---

# Implementation details that matter

## The ids are floats

`ids.data` is a `Float64Array`, so `ids.data[i]` is a number like `16`, not an integer type. Truncate it before using it as an index. A `Float64Array` represents every integer up to 2^53 exactly, so no id will ever have drifted — but the type does not say "integer" and the array index needs one.

## `accumulate` is private

`grad.ts` has an internal `accumulate` helper that the built-in ops use, but it is **not exported**. Your `_backward` has to do the equivalent itself: create the gradient tensor with `zeros([vocabSize, dModel])` the first time, then add into it. Do not assume `weight.grad` is already non-null.

## `backward()` needs a scalar

`TensorValue.backward()` throws unless the node it is called on holds a single number:

```text
  backward() needs a scalar root, got shape [2,3] — collapse with .sum() or .mean() first
```

The output of an embedding lookup is never a scalar, so tests and exercises must call `.sum().backward()`, never `.backward()` directly on the lookup result.

## The `<pad>` row is an ordinary row

Chapter 16 reserved id 0 for `<pad>`, and padding positions will be looked up like any other id — they are real entries in the batch. Nothing here should special-case them. Padding is dealt with in Part 5, where the attention mask stops those positions from influencing anything, which is what the mask from Chapter 16 was built for.

---

# Build it

Implement these pieces in [`src/nn/embedding.ts`](../../src/nn/embedding.ts).

**`constructor(vocabSize, dModel)`** — create `weight` as a `[vocabSize, dModel]` table of small random numbers, wrapped in a single `TensorValue`. Wrap once, at the end: the wrapped node is the leaf the optimizer will update, exactly as in `Linear`.

**`forward(ids)`** — for every id in the input, copy row `id` of the table into the output. Build the result tensor with shape `[...ids.shape, dModel]`, then wire the node by hand: set `_inputs` to the weight, and set `_backward` to scatter the incoming gradient back into the rows that were read, adding rather than assigning.

**`parameters()`** — return the one table. It is a single tensor, so this is a one-element list.

---

# What to implement

| Symbol | Description |
|---|---|
| `new Embedding(vocabSize, dModel)` | Build the `[vocabSize, dModel]` table of small random values. |
| `Embedding.weight` | The table, as one `TensorValue`. |
| `Embedding.forward(ids)` | `[batch, seq]` ids in, `[batch, seq, dModel]` out, by copying rows. |
| `Embedding.parameters()` | `[this.weight]` — one entry. |

The forward pass does no arithmetic at all. The only computation in this chapter is in the backward pass.

---

# Verify

```bash
bun test src/nn/embedding.test.ts
bun run exercises/ch-18-embeddings.ts
```

The checks worth caring about are that the same id always returns the same row, that the output shape is the input shape plus a `dModel` axis, that a row nobody looked up has zero gradient, that a row looked up twice has twice the gradient of a row looked up once, and that a numerical gradient check agrees with the analytic one — the standard requirement for every differentiable operation since Chapter 07.

---

# Checkpoint

You should now be able to answer:

1. Why can't token ids be fed to the network as numbers?
2. What does one-hot fix, and what does it fail to fix?
3. Why is the distance between any two one-hot vectors always the same?
4. Why is multiplying a one-hot by the weight table the same as reading a row?
5. Where does the similarity between two learned embeddings come from, if nobody defines it?
6. What shape comes out of `forward` for ids of shape `[batch, seq]`?
7. Why must the backward pass add into the table rather than assign?
8. What happens to the gradient of a row whose token did not appear in the batch?
9. Why does Chapter 13's initialisation argument not apply to an embedding table?
10. How many parameters does the table hold, and how does that compare to the rest of a model?

---

# The idea to carry forward

An embedding is a lookup table whose rows are learned:

```text
token id  →  row of a [vocabSize, dModel] table  →  a vector the network can work with
```

The forward pass copies a row. The backward pass adds the gradient back into the row it copied, and a row used more than once collects more than one contribution. Everything else — that similar tokens end up with similar vectors, that directions in the table mean something — is a consequence of training, not of anything written into the lookup.

This is the last chapter where the model's input is still just a bag of tokens. Nothing so far knows what order they came in: swap two ids and the set of rows that comes back is the same set. Fixing that is the next chapter.

---

# Next Chapter

## [Chapter 19: Positional Encoding](ch-19-positional-encoding.md)

The embedding for `low` is the same vector whether it is the first word or the last. A transformer looks at all positions at once — there is no left-to-right loop to carry order — so unless something says where each token sits, `"low lower"` and `"lower low"` are the same input. Chapter 19 builds that signal and adds it to the vectors this chapter produced.
