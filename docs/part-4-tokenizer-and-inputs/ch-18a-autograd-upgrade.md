# Chapter 18a: The Autograd Upgrade

> **Part 4 of 6 — Language Model Inputs**
>
> Source: [`src/autograd/grad.ts`](../../src/autograd/grad.ts) and [`src/nn/linear.ts`](../../src/nn/linear.ts)
>
> Tests: [`src/autograd/grad.test.ts`](../../src/autograd/grad.test.ts) and [`src/nn/linear.test.ts`](../../src/nn/linear.test.ts) — the blocks marked *Ch 18a*
>
> Exercise: [`exercises/ch-18a-autograd-upgrade.ts`](../../exercises/ch-18a-autograd-upgrade.ts)

---

# The next chapter cannot start

Chapter 17 ended with token ids. Chapter 18 turns each id into a vector of `dModel` numbers, so two sentences of three tokens become a tensor of shape `[2, 3, dModel]`: two sentences, three tokens in each, `dModel` numbers per token. Every layer from there to the GPT reads that shape.

Try the first thing a transformer does with it. Take `dModel = 4` and Chapter 13's layer, `Linear(4, 5)`:

```text
x              [2, 3, 4]      two sentences, three tokens, four numbers per token
Linear(4, 5)                  expected  →  [2, 3, 5]
```

What comes back is an error:

```text
matMul requires 2-D tensors; got [2,3,4] and [4,5]
```

Nothing is wrong with the layer. `TensorValue.matMul` calls Chapter 04's 2-D `matMul`, and that refuses anything that is not a plain matrix. Every network we have trained so far took one row per example, `[batch, features]`, so the limit never showed. A sentence is not one row. It is a stack of rows.

The same wall appears three more times on the road to the GPT:

| The transformer needs | First in | What `TensorValue` has today |
|---|---|---|
| `Linear` on `[batch, seq, dModel]` | Ch 22, 25, 30 | throws: `matMul` is 2-D |
| attention scores `Q @ Kᵀ` on `[batch, seq, dHead]` | Ch 22, 23 | throws: the same `matMul` |
| LayerNorm, `(x − mean) / √(var + ε)` | Ch 20 | no `sub`, `div`, `sqrt` or `pow` |
| the embedding lookup: fetch row `id` of a table | Ch 18 | no operation at all |

This chapter closes all four gaps before Chapter 18 needs them. It contains no new calculus. Every derivative in it is one you met in Chapter 07 or wrote in Chapter 08, and every shape rule is Chapter 10's. What is new is the bookkeeping for extra axes, and a backward pass of a new kind for the lookup.

---

# A sentence is a stack of rows

Here is `[2, 3, 4]` drawn out:

```text
x [2, 3, 4]

sentence 0   ┌ token 0   →  4 numbers ┐
             │ token 1   →  4 numbers │     a [3, 4] matrix
             └ token 2   →  4 numbers ┘

sentence 1   ┌ token 0   →  4 numbers ┐
             │ token 1   →  4 numbers │     another [3, 4] matrix
             └ token 2   →  4 numbers ┘
```

Read the shape from the right. The last axis holds one token's features. The axis before it says which token. The first axis says which sentence. So `[2, 3, 4]` is two `[3, 4]` matrices stacked — or, if you forget which sentence a row came from, six rows of four.

Both readings matter, for different layers. A `Linear` layer treats every token the same way, so for it the tensor is six rows of four. Attention compares the tokens of one sentence with each other and never with another sentence's, so for it the tensor is two separate matrices.

---

# A matrix multiply only sees the last two axes

Chapter 04's definition, `Z[i][j] = Σₖ A[i][k] · B[k][j]`, touches two axes of each operand: the rows of `A`, the columns of `B`, and the shared `k` between them. Put more axes in front and they say only *which problem this is*. The problems never mix:

$$\boxed{\; Z[b, i, j] \;=\; \sum_k A[b, i, k]\; B[b, k, j] \;}$$

For each batch entry `b`, an ordinary 2-D matmul — and no term ever reads across two values of `b`. With two leading axes, as in Chapter 23's `[batch, heads, seq, dHead]`, `b` becomes a pair (sentence, head) and the rule stays the same.

The forward pass already exists. Chapter 04's `matMulBatch` in `src/tensor/linalg.ts` does exactly this for two stacks with the same leading axes. What is missing is the graph version: a `TensorValue` node with a backward.

Two cases come up, and the transformer needs both:

```text
a pair of stacks    [2, 3, 4] @ [2, 4, 5]  →  [2, 3, 5]    each entry has its own right-hand matrix
a shared matrix     [2, 3, 4] @    [4, 5]  →  [2, 3, 5]    every entry uses the same one
```

Attention's `Q @ Kᵀ` is the first case: each sentence's queries meet that sentence's keys. A `Linear` layer is the second: every sentence goes through the same weights.

Here is the first case with numbers, built so that one entry is something you already know. Entry 0 is Chapter 10's GRAPH 2; entry 1 is new:

```text
A [2, 2, 3]                    B [2, 3, 4]

entry 0   [ 1  2  3 ]          [ 1   2   3   4 ]
          [ 4  5  6 ]          [ 5   6   7   8 ]
                               [ 9  10  11  12 ]

entry 1   [ 1  0  1 ]          [ 1   1   1   1 ]
          [ 0  2  0 ]          [ 1   1   1   1 ]
                               [ 1   1   1   1 ]
```

Each entry multiplies on its own:

```text
Z [2, 2, 4]

entry 0   [ 38  44   50   56 ]     Chapter 10's numbers, untouched
          [ 83  98  113  128 ]

entry 1   [  2   2    2    2 ]     1·1 + 0·1 + 1·1 = 2      0·1 + 2·1 + 0·1 = 2
          [  2   2    2    2 ]
```

Entry 1 changed nothing in entry 0. That is all a leading axis means.

---

# The backward pass, one entry at a time

Since the entries never touch, each entry's gradient is Chapter 10's formula applied to that entry alone:

$$\frac{\partial L}{\partial A}[b] = \frac{\partial L}{\partial Z}[b] \; @ \; B[b]^{\mathsf T} \qquad\qquad \frac{\partial L}{\partial B}[b] = A[b]^{\mathsf T} \; @ \; \frac{\partial L}{\partial Z}[b]$$

With `L = sum(Z)` every upstream gradient is 1, and the example gives:

```text
A.grad [2, 2, 3]               B.grad [2, 3, 4]

entry 0   [ 10  26  42 ]       [ 5  5  5  5 ]     Chapter 10 again: A's entries are the
          [ 10  26  42 ]       [ 7  7  7  7 ]     row sums of B (10 = 1+2+3+4), B's rows
                               [ 9  9  9  9 ]     the column sums of A (5 = 1+4)

entry 1   [  4   4   4 ]       [ 1  1  1  1 ]     a row of all-ones B sums to 4;
          [  4   4   4 ]       [ 2  2  2  2 ]     the columns of [[1,0,1],[0,2,0]]
                               [ 1  1  1  1 ]     sum to 1, 2, 1
```

Every number here was checked against finite differences, and the exercise checks them again.

The place this goes wrong is the little `ᵀ`. In Chapter 10, `transpose(B)` with no axes reversed every axis, which for a matrix is the transpose. For a stack it is not. Take the test shapes, where every size is different:

```text
B               [2, 4, 5]     two 4×5 matrices
reverse all     [5, 4, 2]     the batch axis has moved to the end — meaningless
swap last two   [2, 5, 4]     each 4×5 matrix becomes 5×4 — what the formula means
```

So `Bᵀ` here means *swap the last two axes and leave the leading ones alone*: `transpose(B, [0, 2, 1])` for three axes, `[0, 1, 3, 2]` for four. With sizes as uneven as these, the mistake is loud — `matMulBatch` stops with `matMulBatch inner dims mismatch: 5 vs 4`. With equal sizes it can pass silently, so every test shape in this chapter is lopsided.

The shapes confirm it, the way Chapter 10 taught:

```text
A [2, 3, 4]     B [2, 4, 5]     Z [2, 3, 5]     dZ [2, 3, 5]

dA must be [2, 3, 4]:    dZ [2, 3, 5]  @  Bᵀ [2, 5, 4]   =  [2, 3, 4]   ✓
dB must be [2, 4, 5]:    Aᵀ [2, 4, 3]  @  dZ [2, 3, 5]   =  [2, 4, 5]   ✓
```

---

# One weight, shared by every sentence

Now the second case. Keep the same `A`, but give both entries Chapter 10's `B` as one shared `[3, 4]` matrix. Call it `W`:

```text
Z [2, 2, 4]  =  A [2, 2, 3]  @  W [3, 4]

entry 0   [ 38  44   50   56 ]     as before
          [ 83  98  113  128 ]

entry 1   [ 10  12   14   16 ]     [1, 0, 1] adds rows 0 and 2 of W:   1+9, 2+10, 3+11, 4+12
          [ 10  12   14   16 ]     [0, 2, 0] doubles row 1:             2·5, 2·6,  2·7,  2·8
```

The forward is no harder. The backward raises a question the first case did not. `W` is one tensor, yet each entry computes its own contribution `A[b]ᵀ @ dZ[b]`:

```text
entry 0 says   [ 5  5  5  5 ]          entry 1 says   [ 1  1  1  1 ]
               [ 7  7  7  7 ]                         [ 2  2  2  2 ]
               [ 9  9  9  9 ]                         [ 1  1  1  1 ]
```

`W.grad` has room for one `[3, 4]`. Chapter 08 settled this for a single number used twice: its gradient is the sum of both uses, the `+=`. Chapter 10 settled it for a tensor copied by broadcasting: its gradient sums over the copies. `W` is used once per entry, so it collects all of them:

$$\boxed{\; \frac{\partial L}{\partial W} \;=\; \sum_b A[b]^{\mathsf T} \; @ \; \frac{\partial L}{\partial Z}[b] \;}$$

```text
W.grad [3, 4]   =   [  6   6   6   6 ]     5 + 1
                    [  9   9   9   9 ]     7 + 2
                    [ 10  10  10  10 ]     9 + 1
```

Check it another way. A shared matrix cannot tell which sentence a row came from, so flatten `A`'s leading axis and treat it as four plain rows:

```text
A as [4, 3]    [ 1  2  3 ]
               [ 4  5  6 ]          Aᵀ @ ones([4, 4]) — each row is a column sum of A:
               [ 1  0  1 ]          1+4+1+0 = 6     2+5+0+2 = 9     3+6+1+0 = 10     ✓
               [ 0  2  0 ]
```

The same 6, 9 and 10, through the 2-D formula you already trust. (And `A.grad` is `dZ[b] @ Wᵀ` per entry — the row sums of `W`, `[10, 26, 42]`, in every row of both entries.)

## Two ways to build it

Those two checks are also the two ways to write the method.

**(a) Broadcast, then sum back.** Copy the shared matrix once per entry (Chapter 03's `broadcast` turns `[3, 4]` into `[2, 3, 4]`), run `matMulBatch`, and in backward pass each contribution through `sumToShape` with its parent's shape. Chapter 10 already told you what a copy does in backward, and `sumToShape` already knows how to sum an extra leading axis away. One route covers both cases: for a pair of stacks `sumToShape` is a no-op. The cost is that the shared matrix is copied once per entry.

**(b) Flatten, multiply, reshape.** When the right-hand operand is 2-D, reshape the left one into rows (`[2, 2, 3]` → `[4, 3]`), take the 2-D path you already have, and reshape the result back to `[2, 2, 4]`. Nothing is copied, and the sum over the batch happens inside the 2-D matmul's own sum over rows. This covers only the shared case; the pair of stacks still needs `matMulBatch`.

Either passes the tests. Choose one, and write which in `matMul`'s JSDoc — there is a place for it.

---

# And Linear comes almost for free

Chapter 13's forward pass is one line: multiply `x` by the transposed weight, add the bias. Read it with a batch of sentences in mind:

```text
x                      [2, 3, inputDim]
weight.transpose()        [inputDim, outputDim]     a shared 2-D matrix — the second case
bias                                [outputDim]     broadcast over [2, 3, outputDim]
```

Once your `matMul` handles a shared 2-D operand, that line works on any number of leading axes and `linear.ts` needs no change. The bias needs nothing new either: `add` broadcasts `[outputDim]` across `[2, 3, outputDim]`, and `sumToShape` folds its gradient down two leading axes where Chapter 13 folded one.

`weight.transpose()` with no axes still reverses every axis, and that is still right, because the weight is 2-D. It is the one line to revisit if a weight ever has three axes.

Here is Chapter 13's hand-set layer — rows `sat [1, 0]`, `ran [0, 1]`, `flew [0.5, 0.5]`, bias `[0, 0, 1.5]` — on two sentences of three tokens, two features each:

```text
x [2, 3, 2]                      y [2, 3, 3]

sentence 0    [ 1  2 ]    →      [ 1  2  3   ]     Chapter 12's logits
              [ 0  0 ]    →      [ 0  0  1.5 ]     only the bias is left
              [ 5  6 ]    →      [ 5  6  7   ]
sentence 1    [ 1  0 ]    →      [ 1  0  2   ]
              [ 0  1 ]    →      [ 0  1  2   ]
              [ 2  2 ]    →      [ 2  2  3.5 ]
```

Every token row gets exactly the answer it would get on its own. After `y.sum().backward()`:

```text
b.grad   =   [ 6  6  6 ]          six token positions, a 1 from each
W.grad   =   [ 9  11 ]            every row is the sum of all six token rows:
             [ 9  11 ]            1+0+5+1+0+2 = 9      2+0+6+0+1+2 = 11
             [ 9  11 ]
x.grad   =   [ 1.5  1.5 ]         for every token — the column sums of W
```

Chapter 13's test with four rows gave `b.grad = [4, 4, 4]`. Same sum, more rows.

If you chose route (a) and would rather not copy the weight once per sentence, `Linear.forward` can do route (b) itself: reshape `x` to `[-1, inputDim]` with the graph's `reshape`, run the 2-D line, reshape to `[...leading, outputDim]`. The tests accept both.

## Where these shapes go next

```text
Ch 22   Q, K, V      three Linear layers on [batch, seq, dModel]
        scores       Q [batch, seq, dHead]  @  Kᵀ [batch, dHead, seq]  →  [batch, seq, seq]
        output       weights [batch, seq, seq]  @  V [batch, seq, dHead]
Ch 23   the same with heads: [batch, numHeads, seq, dHead] — two leading axes
Ch 25   the feed-forward block: two Linear layers on [batch, seq, dModel]
Ch 30   the vocabulary head: [batch, seq, dModel] → [batch, seq, vocabSize]
```

---

# Six missing operations

Chapter 20 rescales every token to mean 0 and spread 1. That is LayerNorm, and for one token with features `[1, 2, 3, 6]` it goes:

```text
x                      [  1     2    3    6 ]
mean                   3
x − mean               [ −2    −1    0    3 ]
variance               the mean of the squares:  (4 + 1 + 0 + 9) / 4  =  3.5
√variance              1.870829
(x − mean) / √var      [ −1.069045   −0.534522   0   1.603567 ]
```

(Chapter 20 adds a small ε under the root. With ε = 1e-5 these numbers move only in the sixth decimal place: −1.069043 instead of −1.069045.)

Count the operations: a subtraction, a square, two means, a square root, a division. `TensorValue` has `mean`. It has no `sub`, `pow`, `sqrt` or `div`. Chapter 12's `mseLoss` already met this wall and climbed it by hand: it wrote `x − y` as `x + (−y)` and squared with `mul(d, d)`. A workaround like that is fine once. LayerNorm, the RMSNorm of the modern models, and the next formula you read in a paper need the real operations.

Each one exists already as a plain tensor function from Part 1: `sub` and `div` in `src/tensor/ops.ts`; `exp`, `log`, `sqrt` and `pow` in `src/tensor/math.ts`. What is missing is the graph node: a forward that records its parents, and a backward that knows its local derivative. That is Chapter 11's recipe for a primitive, the one `relu`, `gelu`, `sigmoid` and `softmax` followed:

```text
1. forward    the Part 1 tensor function           → a Tensor
2. wrap       out = new TensorValue(thatTensor)
3. wire       out._inputs = [this]   or   [this, other]
4. backward   out._backward: accumulate (local derivative ⊙ out.grad) into each parent
              — for sub and div through sumToShape, because they broadcast
5. return out
```

The local derivatives are Chapter 07's. The last column says which number each one needs:

| Method | Forward | Local derivative | Reads |
|---|---|---|---|
| `a.sub(b)` | `a − b` | `+1` for `a`, `−1` for `b` | nothing |
| `a.div(b)` | `a / b` | `1/b` for `a`, `−a/b²` for `b` | both inputs |
| `x.exp()` | `eˣ` | `eˣ` | the output |
| `x.log()` | `ln x` | `1/x` | the input |
| `x.sqrt()` | `√x` | `1/(2√x)` | the output |
| `x.pow(n)` | `xⁿ` | `n·xⁿ⁻¹` | the input |

## Subtraction

`[5, 3] − [2, 7] = [3, −4]`. Nudge `a` up a little and the output rises by the same amount: `+1`. Nudge `b` up and the output falls: `−1`. With every upstream gradient 1, `a.grad = [1, 1]` and `b.grad = [−1, −1]`.

LayerNorm uses it with broadcasting — a row mean of shape `[2, 1]` taken from every entry of its row:

```text
x [2, 3]          m [2, 1]          x − m
[ 1  2  3 ]       [ 2 ]             [ −1  0  1 ]
[ 4  6  8 ]       [ 6 ]             [ −2  0  2 ]

m.grad  =  [ −3 ]      each m was used three times, each time with −1
           [ −3 ]
```

That `−3` is Chapter 10's `sumToShape` at work, with a minus sign on every copy.

One property gets its own test. `x.sub(x)` is zero whatever `x` is, so its gradient must be zero: the `+1` and the `−1` both land on `x` and cancel — provided both go through `accumulate`. Overwrite instead, and `x.grad` comes out `−1`.

Chapter 08a's table defined `sub` by composition, `add(other.neg())`. You may do that here (an `add`, plus a `mul` by a constant `−1` leaf), or write it as a primitive. The tests check numbers, not node counts.

## Division

`[6, 1] / [3, 4] = [2, 0.25]`. The numerator's derivative is `1/b`, so `a.grad = [0.333333, 0.25]`. The divisor's is `−a/b²`, so `b.grad = [−6/9, −1/16] = [−0.666667, −0.0625]`. Notice what the second one keeps: the numerator, over the divisor squared. `−1/b²` is the slip to avoid.

LayerNorm divides each row by its own spread, so again the divisor broadcasts:

```text
a [2, 2]        s [2, 1]        a / s
[ 2  4 ]        [ 2 ]           [ 1    2 ]
[ 6  8 ]        [ 4 ]           [ 1.5  2 ]

s.grad  =  [ −(2 + 4) / 2² ]  =  [ −1.5   ]
           [ −(6 + 8) / 4² ]     [ −0.875 ]
```

Chapter 08a's composition was `mul(other.pow(-1))`; once `pow` works, that route is open here too. And `x.div(x)` must have gradient zero, the same cancellation as `x.sub(x)`.

## exp and log

`exp`: `[0, 1, 2]` → `[1, 2.718282, 7.389056]`, and the gradient is the same three numbers. `eˣ` is its own derivative, so the backward reuses `out.data`, exactly as Chapter 08's scalar version did.

`log`: `[1, 2, 4]` → `[0, 0.693147, 1.386294]`, gradient `1/x = [1, 0.5, 0.25]`. It reads the input — `4` gives `0.25` — and never the output `1.386294`. Composed, `log(exp(x))` must have gradient exactly 1 everywhere, because `(1/eˣ)·eˣ = 1`.

These two do not go into the transformer route directly. Softmax (Chapter 11) and `logSumExp` (Chapter 12) are already primitives of their own, each with one hand-written backward. `exp` and `log` complete the set: with them a formula can be built from parts and differentiated with no new backward at all. The exercise does exactly that — it rebuilds `logSumExp` from `sub`, `exp`, `sum` and `log` and checks it against Chapter 12's primitive.

## sqrt and pow

`sqrt`: `[1, 4, 9]` → `[1, 2, 3]`, gradient `1/(2√x) = [0.5, 0.25, 0.166667]` — the output, doubled, in the denominator. At `x = 0` that slope is `1/0`. A token whose features are all equal has variance 0, and that is what the ε under LayerNorm's root is for.

`pow(n)` takes a plain number. The exponent is a constant of the graph, so the node has one parent and `n` gets no gradient — as in Chapter 08.

```text
x = [1, 2, 3]

pow(2)      [ 1  4  9 ]                   2x          [ 2  4  6 ]
pow(3)      [ 1  8  27 ]                  3x²         [ 3  12  27 ]
pow(−1)     [ 1  0.5  0.333333 ]          −1/x²       [ −1  −0.25  −0.111111 ]
pow(0.5)    [ 1  1.414214  1.732051 ]     0.5/√x      [ 0.5  0.353553  0.288675 ]
```

The last row is `sqrt` under another name, and the two must agree on the gradient as well as the value. In the same way `pow(2)` must give the gradient of `x.mul(x)` — Chapter 08's cross-check, two routes to `2x`. And the power rule's exponent is `n − 1`: at `x = 1` the slip `n·xⁿ` gives the same number, so the tests also look at 2 and 3.

---

# Picking rows: the embedding lookup

Chapter 18's `Embedding` is a table with one row per vocabulary token, `[vocabSize, dModel]`. Its forward pass is: for each id, fetch that row. Here is a five-word table with `dModel = 2`, numbered so you can read the row off each value:

```text
table [5, 2]      row 0   the   [ 0.1  0.2 ]
                  row 1   cat   [ 1.1  1.2 ]
                  row 2   sat   [ 2.1  2.2 ]
                  row 3   on    [ 3.1  3.2 ]
                  row 4   mat   [ 4.1  4.2 ]
```

The sentences "the cat sat" and "the mat sat" are ids `[[0, 1, 2], [0, 4, 2]]`, shape `[2, 3]`. The lookup:

```text
out [2, 3, 2]     the [ 0.1  0.2 ]    cat [ 1.1  1.2 ]    sat [ 2.1  2.2 ]
                  the [ 0.1  0.2 ]    mat [ 4.1  4.2 ]    sat [ 2.1  2.2 ]
```

The shape is the ids' shape followed by one row: `[...ids.shape, dModel]`. That is `[batch, seq]` in and `[batch, seq, dModel]` out — the tensor this chapter opened with.

The forward pass does no arithmetic, only copies. So what is its backward? Find the same lookup written as something we already differentiate. Fetching row 2 is what a one-hot row does to a matrix:

```text
[ 0  0  1  0  0 ]  @  table   =   0·row0 + 0·row1 + 1·row2 + 0·row3 + 0·row4   =   row 2
```

Stack one one-hot row per token and the whole lookup is a matmul: `O [6, 5] @ table [5, 2] → [6, 2]`, then reshape to `[2, 3, 2]`. Chapter 10 knows that matmul's backward: `table.grad = Oᵀ @ out.grad`. Row `r` of `Oᵀ` holds a 1 at every position whose id is `r`, so:

$$\boxed{\; \text{table.grad}[r] \;=\; \sum_{p \,:\, \text{ids}[p] = r} \text{out.grad}[p] \;}$$

Each position's gradient goes back to the row it came from, and a row picked twice collects both. That is a **scatter-add**. Say the layers above send back this gradient:

```text
out.grad       the [ 1  0 ]    cat [ 0  1 ]    sat [ 2  2 ]
               the [ 3  1 ]    mat [ 1  1 ]    sat [ 0  4 ]

table.grad     the [ 4  1 ]      1 + 3,  0 + 1
               cat [ 0  1 ]
               sat [ 2  6 ]      2 + 0,  2 + 4
               on  [ 0  0 ]      never picked
               mat [ 1  1 ]
```

Three details of that table are the three ways to get it wrong. "the" is `[4, 1]`, not `[3, 1]`: writing instead of adding keeps only the last use. "on" is `[0, 0]`, not missing: `table.grad` has the table's full shape, as Chapter 10's invariant demands. And the ids get no gradient at all. An id is a label — there is no nudging "cat" by 0.001 — so `ids` is a plain `Tensor`, not a `TensorValue`, and the output's only parent is the table.

Then the one-hot matmul could do the whole job, backward included. What it costs decides. In GPT-2 the vocabulary has 50,257 tokens and `dModel` is 768. A one-hot lookup spends 50,257 × 768 = 38,597,376 multiply-adds per token, and all but 768 of them multiply by zero. The copy moves 768 numbers. So `gather` writes the copy and the scatter-add directly, and the one-hot matmul becomes a referee: one of the tests compares the two, value and gradient.

Two practical points. An id outside `[0, vocabSize)` must throw: reading past the end of a `Float64Array` gives `undefined`, which becomes `NaN`, which spreads without a sound. The tests expect an error whose message says "out of range". And the name: our `gather` is PyTorch's `table[ids]`, the lookup inside `nn.Embedding`. PyTorch's own `torch.gather` is a different operation (it picks one element per position along an axis), so its documentation will not match ours.

In Chapter 18, `Embedding.forward` is one call to this method on the embedding table. And if you tie the embedding table to the output layer in Chapter 30 (an option Chapter 18 describes), the same table is used twice — by `gather` at the bottom and by a matmul at the top — and its gradient is the sum of both, through the `accumulate` you already have.

---

# Build it

Work in this order. Each step has its own tests in the *Ch 18a* blocks of `src/autograd/grad.test.ts`, and `-t` runs one block at a time, for example `bun test src/autograd/grad.test.ts -t "TensorValue.sub"`.

**1. `sub` and `div`.** Binary and broadcasting: each contribution goes through `sumToShape`. Checkpoint: `m.grad = [[−3], [−3]]` and `s.grad = [[−1.5], [−0.875]]`.

**2. `exp`, `log`, `sqrt`, `pow`.** Unary: one parent, local derivative times `out.grad`. Checkpoint: `pow(0.5)` and `sqrt` agree; `log(exp(x))` has gradient 1.

**3. `gather`.** Forward copies one row per id; backward starts from zeros in the table's shape and adds each block of `out.grad` into its row. Checkpoint: "the" collects `[4, 1]` and "on" stays `[0, 0]`.

**4. `matMul`.** Replace the 2-D body. The pair of stacks uses `matMulBatch`; the shared case uses route (a) or (b). The backward transposes the last two axes only — a small helper that builds that permutation for any rank will be called constantly in Part 5. Checkpoint: the doc's stacks give Chapter 10's numbers in entry 0, the shared `W.grad` rows are 6, 9 and 10, and Chapter 10's 2-D tests still pass.

**5. `Linear`.** Run `bun test src/nn/linear.test.ts`. With the shared case handled in `matMul`, the *Ch 18a* block passes with no edit to `linear.ts`. Checkpoint: `b.grad = [6, 6, 6]` and every `W.grad` row `[9, 11]`.

---

# What to implement

| Symbol | File | Description |
|---|---|---|
| `TensorValue.matMul(other)` | `grad.ts` | Rewrite for any leading axes: a pair of stacks, or a shared 2-D operand. Backward swaps the last two axes only; a shared operand's gradient is summed over the leading axes. |
| `TensorValue.sub(other)` | `grad.ts` | `a − b`; gradients `+1` and `−1`, each through `sumToShape`. |
| `TensorValue.div(other)` | `grad.ts` | `a / b`; gradients `1/b` and `−a/b²`, each through `sumToShape`. |
| `TensorValue.exp()` | `grad.ts` | `eˣ`; backward reuses the output. |
| `TensorValue.log()` | `grad.ts` | `ln x`; backward `1/x`, from the input. |
| `TensorValue.sqrt()` | `grad.ts` | `√x`; backward `1/(2·output)`. |
| `TensorValue.pow(exponent)` | `grad.ts` | `xⁿ` for a constant `n`; backward `n·xⁿ⁻¹`. One parent. |
| `TensorValue.gather(ids)` | `grad.ts` | Rows of the table by id, shape `[...ids.shape, d]`. Scatter-add backward. Throws "out of range" for a bad id. |
| `Linear.forward(x)` | `linear.ts` | `[..., inputDim] → [..., outputDim]`. Usually no change once `matMul` is upgraded. |

The seven new methods are stubbed in `grad.ts`, each with its JSDoc. `matMul` and `Linear.forward` are already yours; their JSDoc now carries a *CH 18a UPGRADE* note.

---

# Common pitfalls

- **Transposing every axis in `matMul`'s backward.** Right for a matrix, wrong for a stack: `[2, 4, 5]` becomes `[5, 4, 2]`. Swap the last two axes only.
- **Not summing a shared weight's gradient over the batch.** One contribution per entry gives a `[2, 3, 4]` gradient for a `[3, 4]` weight and breaks the shape invariant; keeping only one entry's contribution gives a gradient of the right shape and the wrong size, silently.
- **Testing with equal sizes.** `[2, 2, 2] @ [2, 2, 2]` lets a wrong transpose, and even a wrong axis, pass. Uneven sizes turn those bugs into errors.
- **Overwriting instead of accumulating.** In `gather`'s backward a repeated token keeps only its last gradient ("the" ends at `[3, 1]`). In `sub`, `x.sub(x)` ends at `−1` instead of `0`.
- **The wrong number in a derivative.** `log` reads the input; `exp` and `sqrt` read the output. The divisor's gradient is `−a/b²`, not `−1/b²`. The power rule is `n·xⁿ⁻¹`, not `n·xⁿ` — and those agree at `x = 1`.
- **A zero under `sqrt` or `log`.** The slope is `1/0`, and it becomes `NaN` one step later. Guarding is the caller's job: Chapter 20 adds ε.
- **An id out of range.** It reads `undefined` and becomes `NaN` quietly. Throw instead.

---

# Verify

```bash
bun test src/autograd/grad.test.ts
bun test src/nn/linear.test.ts
bun run exercises/ch-18a-autograd-upgrade.ts
```

The chapter adds 58 tests: 13 for `matMul` with leading axes, 5 for `sub`, 5 for `div`, 3 for `exp`, 4 for `log`, 3 for `sqrt`, 7 for `pow`, 9 for `gather`, and 9 for `Linear`. Before you start, 57 of them fail on the stubs and the 2-D `matMul`; the one that passes checks that a matmul with mismatched inner sizes still throws. The 401 tests from Chapters 01 to 17 must keep passing — Chapter 10's 2-D `matMul` tests and Chapter 13's `Linear` tests among them.

The gate is Part 2's autograd gate: every new operation passes a numerical gradient check. Each one has a `checkTensorGradient` test (tolerance `1e-5`), and `matMul` has four: a pair of stacks, a shared matrix, four axes, and attention's `Q @ Kᵀ` through a transpose. The checks for `matMul`, `sub`, `div`, `gather` and `Linear` weight the output with an uneven fixed gradient before summing, so a mix-up between rows or batch entries cannot hide behind an upstream of all ones. A shape test tells you that you produced something of the right size. Only finite differences tell you it is the right thing.

---

# Checkpoint

1. A tensor has shape `[2, 3, 4]`. Which axis does a `Linear` layer change, and why does it not matter which sentence a row came from?
2. Attention's `Q @ Kᵀ` is a pair of stacks, not a shared matrix. What would go wrong if one sentence's keys were shared with another's queries?
3. What is `Bᵀ` for `B` of shape `[2, 4, 5]`? What does reversing all the axes give instead?
4. A weight is used by two batch entries whose contributions are `[5, 7, 9]` and `[1, 2, 1]` (one number per row). What is its gradient, and which two earlier chapters gave the rule?
5. Which local derivatives read the input, and which read the output?
6. `x.sub(x)` and `x.div(x)` must have zero gradient. What bug does each test catch?
7. "the" appears twice in a batch. What does its embedding row's gradient look like, and what would writing instead of adding give?
8. Why does `gather` produce no gradient for the ids?
9. The one-hot matmul gives the same answer as `gather`, backward included. Why not use it?

---

# The idea to carry forward

A matrix multiply sees the last two axes; every axis in front of them is a list of separate problems. Everything else in this chapter is one rule from Chapter 08, met for the third and fourth time:

```text
a value used once          →   one gradient
a value used many times    →   the sum of the gradients of every use

Ch 08    a number used twice              +=
Ch 10    a tensor copied by broadcast     sumToShape
Ch 18a   a weight shared by a batch       Σ over the leading axes
Ch 18a   a row picked by several ids      scatter-add
```

And a new operation is a forward from Part 1 plus a local derivative from Chapter 07, wired with Chapter 11's recipe. From here to the GPT, every layer can be composed from operations that already know their backward.

---

# Next Chapter

## [Chapter 18: Token Embeddings](ch-18-token-embeddings.md)

An id is only a label: 22 is not "twice" 11, and neighbouring ids need not be similar tokens. Chapter 18 builds the `Embedding` layer around the `gather` you wrote here — a `[vocabSize, dModel]` table of learned vectors, one row per token, and the first layer of the GPT. Its output is the `[batch, seq, dModel]` tensor that `matMul` and `Linear` can now read.
