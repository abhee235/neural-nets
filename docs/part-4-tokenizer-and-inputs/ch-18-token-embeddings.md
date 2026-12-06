# Chapter 18: Token Embeddings

> **Part 4 of 6 — Language Model Inputs**
>
> Build: [`src/nn/embedding.ts`](../../src/nn/embedding.ts), and two methods of `TensorValue` in [`src/autograd/grad.ts`](../../src/autograd/grad.ts)
>
> Tests: [`src/nn/embedding.test.ts`](../../src/nn/embedding.test.ts), and the *Ch 18* blocks in [`src/autograd/grad.test.ts`](../../src/autograd/grad.test.ts) and [`src/nn/linear.test.ts`](../../src/nn/linear.test.ts)
>
> Exercise: [`exercises/ch-18-embeddings.ts`](../../exercises/ch-18-embeddings.ts)

---

# We have token IDs. Now what?

Chapter 17 solved the first problem:

```text
text
 ↓
BPE
 ↓
token IDs
```

`"low lower"` becomes `[16, 4, 22, 11]`. That is useful for the tokenizer. But the network is about to receive these four numbers directly, and here is the problem: 16 is not "16 times" anything. Token 16 is `low` and token 22 is `lowe` — if we feed 22 and 16 straight into the network, we are claiming `lowe` is **1.375 times** `low`. Nothing about that is true. The tokenizer only needed unique labels, and Chapter 17 was explicit that it handed them out in whatever order it happened to learn merges in — an accident of counting, not of meaning.

So a token ID is a **label**, not a **meaning**. We need another representation.

---

# Our first idea: one-hot vectors

A natural fix is to give every token its own position instead of a shared number line. For a vocabulary of four tokens:

```text
token 0 → [1, 0, 0, 0]
token 1 → [0, 1, 0, 0]
token 2 → [0, 0, 1, 0]
token 3 → [0, 0, 0, 1]
```

This is called **one-hot encoding**. Now there is no fake ordering — token 0 isn't smaller than token 3, they simply occupy different positions. That fixes the first problem.

It does not fix the second one. Measure the distance between the one-hot vectors for three of our own tokens — the space (id 4), `low` (id 16), `lowe` (id 22):

```text
distance( onehot(4),  onehot(16) )  =  1.414214
distance( onehot(16), onehot(22) )  =  1.414214
distance( onehot(4),  onehot(22) )  =  1.414214
```

Every pair is exactly `√2` apart. The space is exactly as far from `low` as `low` is from `lowe`. **One-hot cannot express that two tokens are alike**, because in one-hot no two tokens are ever more alike than any other pair.

---

# One-hot times the table is just a lookup

We are not going to stop at one-hot — it is an argument, not something to compute. Multiply a one-hot vector by a table of numbers and see what survives.

Suppose we multiply a one-hot vector by a small demonstration table — six rows, four numbers each, so every value fits on the page and the arithmetic can be checked by hand.

<div align="center">
  <img src="../assets/ch-18/onehot-is-lookup.svg" alt="A diagram showing a one-hot column multiplied by a six-row, four-column table W. The one-hot holds a 1 in position four, drawn as an amber box, and zeros elsewhere drawn as faint grey boxes. Beside each zero the matching row of W is faint grey, annotated times zero, all zero, discarded. Beside the 1, row four of W is drawn in bold red holding minus 0.10, 0.00, 0.10 and 0.20, annotated times one, survives. Below, an equals sign leads to an amber result row holding exactly those same four numbers, labelled which is exactly W row four. A footer reads: so the multiply can be skipped entirely, copy row four and be done." />
</div>

*Figure 1: every row but one is multiplied by zero, so the product is just that one row.*

Every output number is a sum over all six rows, one term per row of the table. But the one-hot vector is zero everywhere except one position, so five of those six terms vanish — and a sum of five zeros plus one row is just that row. `oneHot(4) @ W` equals `W[4]`, exactly.

That multiply spent 6 × 4 = 24 multiplications to fetch 4 numbers. At GPT-2's size — 50,257 tokens, 768 numbers per row — it would spend 50,257 × 768 = 38,597,376 multiply-adds on every single token, and all but 768 of them would multiply by zero. The copy moves 768 numbers.

So do not build the one-hot vector, and do not do the multiply. Go straight from the ID to the row:

```text
ID
 ↓
lookup row
 ↓
embedding vector
```

One-hot was never something to compute. It was the argument for why a lookup is the right thing to do — and having made the argument, it disappears.

---

# What if the row's numbers could be learned?

Notice what the table `W` in that argument actually was: any six rows of numbers would have made the arithmetic work. What makes a table *useful* is if its numbers can be trained.

We need to choose how many numbers go in each row. Keep it small for this chapter — `dModel = 4` — so one token might be represented as `low → [0.2, -0.1, 0.7, 0.3]`. `dModel` simply means: how many numbers represent one token inside the model. It is a design choice. A larger value gives each token more room to be represented, but also makes later parts of the model larger.

This is a different knob from `vocabSize`. BPE decided how many *different* tokens exist — that's `vocabSize`. The model designer decides how many numbers describe *each* token — that's `dModel`:

```text
BPE:     How many different tokens do we have?    →  vocabSize
Model:   How many numbers represent each token?   →  dModel
```

For our small model, `dModel = 4` is fine. Larger models use much larger values, but the idea stays exactly the same.

---

# Put every token's vector in one table

Suppose we have `vocabSize = 6` and `dModel = 4`. Keep every token's vector in one matrix:

```text
W =

[token 0]  [ ... ... ... ... ]
[token 1]  [ ... ... ... ... ]
[token 2]  [ ... ... ... ... ]
[token 3]  [ ... ... ... ... ]
[token 4]  [ ... ... ... ... ]
[token 5]  [ ... ... ... ... ]
```

Its shape is `[vocabSize, dModel]`, so here `[6, 4]`. Each row belongs to one token. `W[4] = [0.2, -0.1, 0.7, 0.3]` means `embedding(4) = [0.2, -0.1, 0.7, 0.3]`.

So an embedding layer is simply **a learned lookup table**.

---

# Connect it to Chapter 17

We have been using this sentence since the start of the chapter. Chapter 17 turns `"low lower"` into `[16, 4, 22, 11]`; now embedding does this:

```text
[16, 4, 22, 11]
        ↓
     lookup
        ↓
[
  vector for 16,
  vector for 4,
  vector for 22,
  vector for 11
]
```

<div align="center">
  <img src="../assets/ch-18/table-to-sequence.svg" alt="A diagram of the embedding forward pass on the sentence low lower from Chapter 17, which tokenizes to ids 16, 4, 22 and 11. On the left is the table W of shape 23 by 4, drawn as rows of four numbers. Most rows are faint grey; rows 4, 11, 16 and 22 are bold red with amber row-number labels, and ellipses stand in for rows not shown. In the middle, four amber boxes hold 16, 4, 22 and 11, labelled ids with shape 1 by 4, with the tokens low, space, lowe and r written underneath. An arrow points right to the output, labelled shape 1 by 4 by 4, showing four rows of four numbers, one per id. A footer reads: the ids keep their shape and gain one axis, and nothing is computed, the numbers on the right are copies of the numbers on the left." />
</div>

*Figure 2: the tokenizer picked the rows; the embedding hands them back.*

So the tokenizer answers "which token is this?" and the embedding answers "what numbers should represent this token?" That is the connection between the two chapters.

---

# From one token to a batch

Our token IDs are `[16, 4, 22, 11]`. Four tokens, so `seqLen = 4`. Each token becomes a vector of length `dModel`, so the shape changes from `[seqLen]` to `[seqLen, dModel]` — here, from `[4]` to `[4, 4]`. Nothing complicated: the same four positions, one vector attached to each.

During training we usually process several examples together. Put `[16, 4, 22, 11]` beside a second sentence from the same tokenizer, `"low lowest"` → `[16, 4, 16, 18]` (`low`, the space, `low`, `est`): two examples, four tokens each, so the ids tensor is `[batch, seq] = [2, 4]`. Embedding adds the vector dimension, taking `[2, 4]` to `[2, 4, 4]`, or `[batch, seq, dModel]`.

<div align="center">
  <img src="../assets/ch-18/batch-shapes.svg" alt="A diagram showing a batch of ids becoming a batch of vectors. On the left, an ids tensor labelled shape 2 by 4 is drawn as two rows of four amber boxes: the first row holds 16, 4, 22 and 11, the second holds 16, 4, 16 and 18, labelled e0 and e1. An arrow labelled embedding points right. On the right, an output labelled shape 2 by 4 by 4 is drawn as two stacked slabs, one per example, each slab having four rows with the id in an amber box and four red cells beside it standing for that token's four numbers. A footer reads: 2 arrow examples, 4 arrow tokens per example, 4 arrow numbers per token." />
</div>

*Figure 3: the batch keeps its two axes and gains a third.*

Read the three numbers as: 2 → examples, 4 → tokens per example, 4 → numbers per token. That's all the shape means — and it is the shape every layer from here to the GPT will read.

---

# How the table actually learns

Every number in the table so far has been made up for illustration. Here is what is actually in it, and how it gets there.

## The table starts random

At the beginning, the table contains small random numbers — for example `W[16] = [0.03, -0.01, 0.02, 0.01]`. Those numbers do not have useful meaning yet. The embedding table is a set of trainable parameters, just like the weights in Chapter 13's `Linear` layer.

This is worth being precise about, because "a token ID maps to a learned vector" is a little sloppy at the very beginning — there are no learned vectors when training starts. More accurately:

> **A token ID selects a row of the embedding table. That row starts with random values, and training gradually turns it into a learned representation.**

So the timeline is:

```text
Before training:      During training:      After lots of training:

token ID              token ID              token ID
   ↓                     ↓                     ↓
randomly              current row           learned
initialized row          ↓                  embedding
                      model
                         ↓
                      loss
                         ↓
                      gradient
                         ↓
                      update row
```

That is exactly the same pattern as the `Linear` layer. Its weights don't start out learned either — you create a random `W` and `b`, and training turns them into learned parameters. The table exists from the moment the constructor runs; it is not *built* by learning, it is *changed* by learning.

The update itself is the plain SGD/Adam step you already know: `W[16] ← W[16] - learningRate × gradient`. So embeddings are not special because they learn *differently*. They are special because their forward operation is a lookup rather than an ordinary arithmetic expression — which is exactly why the loss has to come from somewhere else.

## The loss comes from prediction, not comparison

Nothing in training ever asks whether the row for one token is similar to another's. To see where the loss actually comes from, step outside our tokenizer's ids for a moment and use a plain sentence, because we want a case where "what comes next" is obvious to a human reader too.

Suppose the training data contains `"The cat sat"`. The tokenizer converts it into ids, the embedding looks them up, and those vectors go through the rest of the network. Eventually the model produces probabilities for the next token:

```text
sat   0.20
ran   0.10
flew  0.05
...
```

But the training *text* tells us what actually came next. The real sentence was `"The cat sat"`, so the target is `sat` — and *now* we can calculate the loss, `-log(0.20)`.

Notice where that target came from:

```text
input          target

"The"          "cat"
"The cat"      "sat"
```

Nobody hand-labelled `"The cat" → "sat"`. The sentence already said so. This is **self-supervised learning**: language-model training builds its own labels out of the sequence, one per position.

<div align="center">
  <img src="../assets/ch-18/where-the-loss-comes-from.svg" alt="A vertical flow diagram of the very first training step, before anything has been learned. At the top is the sentence The cat sat, which splits into an amber box holding input cat, labelled the word before, and a green box holding target sat, labelled the word that actually followed. An arrow leads down from the input to a row of four red boxes holding the random numbers plus 0.0188, minus 0.0279, minus 0.0136 and plus 0.0074, annotated random numbers, this row has learned nothing at all yet. That feeds a blue box labelled rest of the network, which produces a bar chart headed what the model thinks comes next, with six near-equal bars for cat, dog, car, sat, ran and drove, each about 0.167, the bar for sat outlined in green, annotated every word gets about one sixth, the model has no idea, and that is fine. Below is an amber box reading loss equals minus the natural log of 0.167 equals 1.7913, noted as exactly the loss of a model that knows nothing since the natural log of 6 is 1.7918. A dashed red arrow labelled backward runs back up the right-hand side to the row, and beneath are the gradient that reaches that row, minus 0.1123, plus 0.4184, minus 0.5356 and plus 0.5735, and the row after one optimizer step, plus 0.0688, minus 0.0779, plus 0.0364 and minus 0.0426. A footer reads: nothing compared cat with dog, the only question asked was, did the model predict the next word?" />
</div>

*Figure 4: one real training step, before anything is learned. The model spreads its guess evenly, and `-ln(0.167) = 1.7913` — which is `ln(6)`, the exact loss of a model that knows nothing.*

The loss never asks "is the embedding of `cat` similar to the embedding of `dog`?" It asks: **did the entire model make a good prediction?** The gradient then travels back along the same path the forward pass took, and reaches the row for `cat`. The optimizer changes that row. The embedding is learned **indirectly, through the prediction task** — never by being told two tokens are alike.

One distinction worth keeping straight while we're here: the tokenizer's mapping (`"cat" → 27`) is fixed the moment Chapter 17's BPE training finishes, and never changes again. The embedding's mapping (`27 → vector`) is learned during *this* training, and keeps changing for as long as the model trains. Two different trainings, learning two different things, at two different stages.

## Which rows actually move

Back to our own vocabulary. Suppose a batch contains `[16, 4, 22, 11]` — only rows 16, 4, 22 and 11 were looked up. Every other row in the table did not participate in this forward pass, so it receives no gradient from this batch:

```text
row 4   ← gradient
row 11  ← gradient
row 16  ← gradient
row 22  ← gradient

other rows
        ← no gradient from this batch
```

Now suppose `low` appears twice in a batch, `[16, 4, 16, 11]`. Row 16 is looked up at **two** positions, so it collects two gradient contributions, and they must be **added** — `weight.grad[16] += gradient1`, then `+= gradient2` — never overwritten with just the last one. This is a **scatter-add**.

<div align="center">
  <img src="../assets/ch-18/scatter-add.svg" alt="A four-frame animation of the embedding backward pass for ids 2, 5 and 2 on a six-row, three-column gradient table with an upstream gradient of all ones. The first frame is headed before backward, weight dot grad is all zeros, and shows all six rows holding 0.00 in faint grey. The second frame is headed output position 0 came from id 2, add one one one into row 2, and row 2 turns red holding 1.00 1.00 1.00 marked used once. The third frame is headed output position 1 came from id 5 and row 5 turns red holding 1.00 1.00 1.00 while row 2 stays amber. The fourth frame is headed output position 2 came from id 2 again and row 2 turns red holding 2.00 2.00 2.00 marked used twice so the two gradients add. Rows 0, 1, 3 and 4 stay grey at 0.00 throughout, marked never looked up, stays zero. A footer reads: a row nobody looked up gets no gradient at all so the optimizer leaves it alone, and this is why the backward pass is a scatter-add and not a scatter-assign." />
</div>

*Figure 5: a small demo table, six rows, so every number in the animation can be checked by hand. Row 2 is looked up twice and ends at 2.00, while untouched rows stay at zero.*

```text
forward:                    backward:

ID                          gradient
 ↓                           ↓
gather a row                scatter-add into that row
```

## Why this makes similar tokens end up similar

Return to `cat` and `dog` from a moment ago. At the very start there is no useful relationship between their rows — both are just random vectors, and the model knows nothing about their meanings. Nobody tells it `cat ≈ dog`.

Now suppose that across a huge dataset:

```text
cat    appears near:   pet, eats, sleeps, kitten...
dog    appears near:   pet, eats, sleeps, puppy...
zebra  appears near:   horse, stripes, safari...
```

Training repeatedly changes the rows according to the contexts in which those tokens appear. If two tokens are useful in similar situations, their gradients push their vectors in similar directions, and over many updates structure emerges in the embedding space.

<div align="center">
  <img src="../assets/ch-18/similarity-emerges.svg" alt="A before-and-after comparison of a tiny trained embedding table. The training task is described at the top: cat and dog are both followed by the words sat and ran, while car is followed by drove. Each side shows three rows labelled cat, dog and car, and each row draws its four numbers as small signed bars extending right for positive and left for negative from a centre line, with the numeric values printed beside them. On the left, headed before training, random rows with no structure, the bars are tiny and unrelated, and cosine of cat and dog is minus 0.5228 while cosine of cat and car is minus 0.7343. On the right, headed after 400 steps, cat and dog have converged, the bars for cat and dog are visibly identical in size and direction while car's point the opposite way, and cosine of cat and dog is plus 0.9998 while cosine of cat and car is minus 0.4948. A footer reads: nobody wrote down that a cat is like a dog, the rows moved there on their own." />
</div>

*Figure 6: a real training run. `cos(cat, dog)` goes from −0.5228 to +0.9998, purely because the two words are followed by the same words.*

> **Want to see this on real prose?** [Deep Dive — What an embedding table learns from one paragraph](../deep-dives/ch-18-embeddings-on-a-paragraph.md) trains an 87-word table on a 240-word paragraph, measures whether the structure is real, and finds that one of the obvious ways to measure it is not a measurement at all.

So: **similarity is learned from the training task. It is not stored in the token ID.** Meaning is not put into the embedding — it emerges from the training objective.

---

# The backward pass

Earlier, in "Which rows actually move," we saw this by example: unused rows stay at zero, a repeated id's contributions add. It is worth deriving where that rule comes from, because every property we claimed there falls out of a single line of algebra.

## Write the forward pass down as an equation

For output position `i` and column `j`:

```text
out[i][j] = W[ids[i]][j]
```

That is the whole forward pass. No sums, no products — output cell `[i][j]` **is** weight cell `[ids[i]][j]`, copied.

## Ask where one weight cell went

Take a case small enough to check by hand: three words, two numbers each, and `ids = [2, 0, 2]`.

```text
W = [[1, 2],        ids = [2, 0, 2]        out = [[5, 6],
     [3, 4],                                      [1, 2],
     [5, 6]]                                      [5, 6]]
```

Now pick one cell of the table and ask where it ended up. `W[2][0]` holds 5, and 5 appears **twice** in the output, because `ids[0]` and `ids[2]` are both 2:

```text
        W[2][0] = 5
           │
           ├──────────►  out[0][0]        because ids[0] = 2
           └──────────►  out[2][0]        because ids[2] = 2
```

That is Chapter 8's fan-out picture — one value feeding more than one place — and Chapter 8's rule for a value used more than once was to **add** its contributions.

## The chain rule, once

The loss depends on `W[2][0]` only through the two output cells it was copied into, so:

```text
dL/dW[2][0]  =  dL/dout[0][0]  +  dL/dout[2][0]
```

Notice there are no multipliers on those edges. In Chapter 13 each edge carried a factor because the forward pass *multiplied*; here the forward pass *copied*, so each edge's derivative is 1 and the gradient passes straight through unchanged.

In general, for any row `r` and column `c`:

```text
dL/dW[r][c]  =  sum of dL/dout[i][c]  over every position i where ids[i] = r
```

That one line is the entire backward pass.

## Check it on numbers

Give every output cell its own upstream gradient, so each contribution can be traced:

```text
dL/dout = [[1, 2],
           [3, 4],
           [5, 6]]

  row 2   looked up at positions 0 and 2   ->   c=0:  1 + 5  = 6     c=1:  2 + 6  = 8
  row 0   looked up at position 1          ->   c=0:      3  = 3     c=1:      4  = 4
  row 1   never looked up                  ->   c=0: no terms = 0    c=1: no terms = 0

dL/dW = [[3, 4],
         [0, 0],
         [6, 8]]
```

## Every claim we made reads straight off that line

**A row nobody looked up gets zero.** Its sum has no terms, and an empty sum is 0. That is row 1.

**A row used twice collects both contributions.** Its sum has two terms, and they add: `1 + 5 = 6`. That is row 2, and it is why the operation is a scatter-**add**. Assigning would keep only the last term and quietly halve that token's learning.

**Columns never mix.** The sum runs over positions `i`, never over columns — `dL/dW[r][c]` only ever collects `dL/dout[i][c]`, the same column `c`. Column 0 of a row is fed by column 0 of the output and nothing else.

**The ids get no gradient at all.** An id is a label: there is no nudging `cat` by 0.001. So `ids` is a plain `Tensor`, not a `TensorValue`, and the table is the lookup's only parent.

## The one-hot matmul agrees

There is a second road to the same line, and it makes a good check. Figure 1 showed that the lookup equals `onehot(ids) @ W`, and Chapter 10 already knows a matmul's backward: `W.grad = Oᵀ @ out.grad`. For `ids = [2, 0, 2]`:

```text
O = [[0, 0, 1],      Oᵀ = [[0, 1, 0],      Oᵀ @ dL/dout = [[3, 4],     row 0: position 1
     [1, 0, 0],            [0, 0, 0],                       [0, 0],     row 1: no position
     [0, 0, 1]]            [1, 0, 1]]                       [6, 8]]     row 2: positions 0 + 2
```

Row `r` of `Oᵀ` holds a 1 at every position whose id is `r`, so the matmul adds exactly those positions' gradients: the scatter-add, the same `[[3, 4], [0, 0], [6, 8]]`. One of the tests uses this as a referee: the lookup and the one-hot matmul must agree, in value and in gradient. We still never run the matmul for real — at GPT-2's size it is those 38 million multiply-adds per token.

## So the code is

```text
id = 16

incoming gradient
       ↓
weight.grad[16] += gradient
```

If the same ID occurs again, its gradients are added to the same row. Rows that were never used remain unchanged by this batch. This is the only genuinely new autograd pattern in this chapter.

---

# The lookup belongs in the autograd engine

Where should that `+=` live? It could sit inside the embedding layer, as a backward closure written by hand. But it is a backward rule like `add`'s or `matMul`'s, and those all live on `TensorValue` in `grad.ts`. So the lookup becomes one more graph operation there, called `gather`:

```text
table.gather(ids)       table [vocabSize, dModel]      ids: any shape, whole numbers

  forward               copy row ids[p] into block p          →  [...ids.shape, dModel]
  backward              add block p of out.grad into row ids[p]
```

The embedding layer's forward pass is then one call, `this.weight.gather(ids)`. Two things come with that.

**A table used twice still gets one correct gradient.** The scatter-add hands its result to the same `accumulate` as every other operation. Chapter 30 can reuse the embedding table as the model's last layer — a trick called weight tying — and then the table is used by `gather` at the bottom and by a matmul at the top. Both gradients add up in one place, with no special code.

**The ids are checked in one place.** Our `Tensor` stores values in a `Float64Array`, so an ID such as 16 arrives as `16.0` — a JavaScript number, not an integer type. Doubles hold every whole number exactly, so `16.0` is a safe row number. An id outside `[0, vocabSize)` is not: reading past the end of a `Float64Array` gives `undefined`, which becomes `NaN`, which spreads through the network without a sound. So `gather` throws instead, with a message that says the id is out of range. A fractional id such as `16.7` throws too — something upstream broke, and guessing a row would hide it.

One note on the name. Our `gather` is what PyTorch writes as `table[ids]`, the lookup inside its `nn.Embedding`. PyTorch's own `torch.gather` is a different operation (it picks one element per position along an axis), so its documentation will not match ours.

---

# Hand the batch to the next layer

The embedding's output is `[batch, seq, dModel]` — `[2, 4, 4]` for our two sentences. Look back at Figure 4: after the lookup comes "the rest of the network", and it ends by turning every token's vector into one score per vocabulary token. That is Chapter 13's `Linear` layer: `Linear(4, 23)`, four numbers in and 23 scores out, one for each token Chapter 17 learned.

```text
x               [2, 4, 4]       two sentences, four tokens, four numbers per token
Linear(4, 23)                   expected  →  [2, 4, 23]
```

With the `matMul` you wrote in Chapter 10, what comes back is an error:

```text
matMul requires 2-D tensors; got [2,4,4] and [4,23]
```

Nothing is wrong with the layer. `TensorValue.matMul` calls Chapter 04's 2-D `matMul`, and that refuses anything that is not a plain matrix. Every network we have trained so far took one row per example, `[batch, features]`, so the limit never showed. A sentence is not one row. It is a stack of rows.

The same wall stands in front of almost every chapter still to come:

| The transformer needs | First in |
|---|---|
| `Linear` on `[batch, seq, dModel]` | Ch 22, 25, 30 |
| attention scores `Q @ Kᵀ` on `[batch, seq, dHead]` | Ch 22, 23 |

So before we leave the embedding, the layer after it has to learn to read its output.

## A sentence is a stack of rows

Look at Figure 3 again. Read the shape `[2, 4, 4]` from the right: the last axis holds one token's numbers, the axis before it says which token, and the first axis says which sentence. So `[2, 4, 4]` is two `[4, 4]` matrices stacked — or, if you forget which sentence a row came from, eight rows of four.

Both readings matter, for different layers. A `Linear` layer treats every token the same way, so for it the tensor is eight rows of four. Attention (Chapter 22) compares the tokens of one sentence with each other and never with another sentence's, so for it the tensor is two separate matrices.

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

Here is the first case on a small demonstration, built so that one entry is something you already know. Entry 0 is Chapter 10's GRAPH 2; entry 1 is new:

```text
A [2, 2, 3]                    B [2, 3, 4]

entry 0   [ 1  2  3 ]          [ 1   2   3   4 ]
          [ 4  5  6 ]          [ 5   6   7   8 ]
                               [ 9  10  11  12 ]

entry 1   [ 1  0  1 ]          [ 1   1   1   1 ]
          [ 0  2  0 ]          [ 1   1   1   1 ]
                               [ 1   1   1   1 ]
```

<div align="center">
  <img src="../assets/ch-18/matmul-per-entry.svg" alt="A diagram of one batched matrix multiply split into its two entries. The headline reads A [2, 2, 3] at B [2, 3, 4] gives Z [2, 2, 4], with the subtitle a matmul only looks at the last two axes, the leading axis is a list of separate problems. Two horizontal bands follow, one per entry, each with an amber label on the left. The top band, labelled entry 0 and noted Chapter 10's numbers, shows the blue 2 by 3 matrix A[0] holding 1, 2, 3 and 4, 5, 6, times the blue 3 by 4 matrix B[0] holding 1 to 12 row by row, equals the green 2 by 4 matrix Z[0] holding 38, 44, 50, 56 and 83, 98, 113, 128. The bottom band, labelled entry 1 and noted new numbers, shows A[1] holding 1, 0, 1 and 0, 2, 0, times B[1] holding all ones, equals Z[1] holding 2 in all eight cells. Above each matrix is its own shape, [2, 3], [3, 4] and [2, 4], in both bands. A dashed red line runs between the bands, labelled no term ever reads across entries. Beneath is the rule Z[b, i, j] equals the sum over k of A[b, i, k] times B[b, k, j], b only says which problem, and a footer: Z[b] equals A[b] at B[b], one ordinary matmul per entry, and entry 1 changed nothing in entry 0." />
</div>

*Figure 7: a matmul only reads the last two axes. Entry 0 is Chapter 10's product, untouched, and entry 1 is a separate problem that never reads across the line.*

Entry 0 is Chapter 10's `[[38, 44, 50, 56], [83, 98, 113, 128]]`, untouched. In entry 1 every cell is `1·1 + 0·1 + 1·1 = 2` or `0·1 + 2·1 + 0·1 = 2`. Entry 1 changed nothing in entry 0. That is all a leading axis means.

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

The place this goes wrong is the little `ᵀ`. In Chapter 10, `transpose(B)` with no axes reversed every axis, which for a matrix is the transpose. For a stack it is not. Take shapes where every size is different:

<div align="center">
  <img src="../assets/ch-18/swap-last-two.svg" alt="A diagram contrasting two ways to transpose a stack of matrices. The headline reads for a stack, B transposed means swap the last two axes, with the subtitle the backward pass needs dA[b] equals dZ[b] at B[b] transposed, each entry's own matrix, transposed. At the top is B of shape [2, 4, 5], read as [batch, rows, cols]: two blank 4 by 5 grids side by side, entry 0 in blue and entry 1 in amber. A red arrow leads down-left to transpose(B), reverse all axes, giving shape [5, 4, 2], read as [cols, rows, batch], marked with a red cross. It is drawn as five 4 by 2 grids labelled 0 to 4, each with one blue column and one amber column, annotated the batch axis has moved to the end, meaningless, every matrix now holds a column from each entry. A green arrow leads down-right to transpose(B, [0, 2, 1]), swap the last two, giving shape [2, 5, 4], read as [batch, cols, rows], marked with a green tick. It is drawn as two 5 by 4 grids, entry 0 all blue and entry 1 all amber, annotated each 4 by 5 matrix becomes 5 by 4, and each one still belongs to a single entry. A footer reads: dA equals dZ at B transposed with dZ [2, 3, 5], and dZ at [5, 4, 2] gives matMulBatch inner dims mismatch: 5 vs 4; with uneven sizes the mistake is loud, with equal sizes it can pass silently." />
</div>

*Figure 8: reversing every axis sends the batch axis to the end, so each "matrix" mixes both entries; swapping only the last two turns each 4 × 5 matrix into a 5 × 4 one and keeps the entries apart.*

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

`W.grad` has room for one `[3, 4]`. You met this question earlier in this chapter: a row of the embedding table picked by two ids collected **both** gradients. It is Chapter 08's rule for a number used twice, the `+=`, and Chapter 10's for a tensor copied by broadcasting. `W` is used once per entry, so it collects all of them:

$$\boxed{\; \frac{\partial L}{\partial W} \;=\; \sum_b A[b]^{\mathsf T} \; @ \; \frac{\partial L}{\partial Z}[b] \;}$$

<div align="center">
  <img src="../assets/ch-18/shared-weight-sum.svg" alt="A three-frame animation of the backward pass for a weight shared by both batch entries. The headline reads one W shared by every entry, its gradient is the sum over the entries, with the subtitle Z equals A at W with A [2, 2, 3] and one shared W [3, 4], Chapter 10's B, and L equals sum(Z), so dZ is all ones. On the left of each frame an entry's contribution is computed: A[b] transposed, shape [3, 2], times dZ[b], shape [2, 4], equals a [3, 4] contribution. A red arrow labelled plus-equals carries it into W.grad, a 3 by 4 grid on the right. The first frame is headed before backward, W.grad is all zeros: every W.grad cell holds 0 in faint grey, the left-hand grids are empty, and the note reads each entry b will hand W its own A[b] transposed at dZ[b]. The second frame is headed entry 0 adds A[0] transposed at dZ[0] into W.grad. A[0] transposed holds 1, 4 / 2, 5 / 3, 6 and dZ[0] is all ones. The red contribution has rows of 5s, 7s and 9s, noted as row sums of A[0] transposed such as 1 + 4 = 5. W.grad turns red holding rows of 5s, 7s and 9s, marked 0 + 5, 0 + 7 and 0 + 9. The third frame is headed entry 1 adds A[1] transposed at dZ[1] on top of it. A[1] transposed holds 1, 0 / 0, 2 / 1, 0 and the contribution has rows of 1s, 2s and 1s. W.grad becomes rows of 6s, 9s and 10s, marked 5 + 1, 7 + 2 and 9 + 1 and labelled entry 0 + entry 1. A footer reads: W is used once per entry, so its gradient is the sum over entries, the sum over b of A[b] transposed at dZ[b], and the scatter-add rule again: a tensor used twice gets both gradients added." />
</div>

*Figure 9: W is used once per entry, so its gradient is the sum of both contributions: rows of 5, 7, 9 plus rows of 1, 2, 1 give 6, 9, 10, the same `+=` as the embedding row looked up twice.*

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

The same 6, 9 and 10, through the 2-D formula you already trust. (And `A.grad` is `dZ[b] @ Wᵀ` per entry — the row sums of `W`, `[10, 26, 42]`, in every row of both entries.) If you keep only one entry's contribution instead of the sum, the gradient has the right shape and the wrong size, and nothing complains.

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

# Build it

Work in this order. Each step has its own tests, and `-t` runs one block at a time.

**1. `TensorValue.gather(ids)`** in [`src/autograd/grad.ts`](../../src/autograd/grad.ts) — the lookup. Forward copies one row per id into an output of shape `[...ids.shape, dModel]`. Backward starts from zeros in the table's shape and adds each block of `out.grad` into its row, then hands the result to `accumulate`. An id outside the table, or not a whole number, throws "out of range". Checkpoint: `bun test src/autograd/grad.test.ts -t gather` — a row picked twice holds the sum, a row never picked holds zeros.

**2. `Embedding`** in [`src/nn/embedding.ts`](../../src/nn/embedding.ts):

- **`constructor(vocabSize, dModel)`** — create `weight.shape = [vocabSize, dModel]` using small random values. The whole table is one trainable `TensorValue`.
- **`forward(ids)`** — one call to `gather` on the table. Input is `[batch, seq]` and output is `[batch, seq, dModel]`. The forward pass is a lookup, not a matrix multiplication.
- **`parameters()`** — return `[this.weight]`. The entire embedding table is one trainable parameter.

Checkpoint: `bun test src/nn/embedding.test.ts`.

**3. `TensorValue.matMul(other)`** in `grad.ts` — replace the 2-D body. The pair of stacks uses `matMulBatch`; the shared case uses route (a) or (b). The backward transposes the last two axes only — a small helper that builds that permutation for any rank will be called constantly in Part 5. Checkpoint: `bun test src/autograd/grad.test.ts -t "leading"` — entry 0 gives Chapter 10's numbers, the shared `W.grad` rows are 6, 9 and 10, and Chapter 10's 2-D tests still pass.

**4. `Linear`** — run `bun test src/nn/linear.test.ts`. With the shared case handled in `matMul`, its *Ch 18* block passes with no edit to `linear.ts`. Checkpoint: `b.grad = [6, 6, 6]` and every `W.grad` row `[9, 11]`.

---

# What to implement

| Symbol | File | Description |
|---|---|---|
| `TensorValue.gather(ids)` | `grad.ts` | Rows of the table by id, shape `[...ids.shape, dModel]`. Scatter-add backward. Throws "out of range" for a bad id. |
| `Embedding` constructor | `embedding.ts` | A `[vocabSize, dModel]` table of small random numbers, wrapped once as one `TensorValue`. |
| `Embedding.forward(ids)` | `embedding.ts` | `[batch, seq]` → `[batch, seq, dModel]`, through `gather`. |
| `Embedding.parameters()` | `embedding.ts` | `[this.weight]`. |
| `TensorValue.matMul(other)` | `grad.ts` | Any leading axes: a pair of stacks, or a shared 2-D operand. Backward swaps the last two axes only; a shared operand's gradient is summed over the leading axes. |
| `Linear.forward(x)` | `linear.ts` | `[..., inputDim]` → `[..., outputDim]`. Usually no change once `matMul` is upgraded. |

---

# Verify

```bash
bun test src/nn/embedding.test.ts
bun test src/autograd/grad.test.ts -t "Ch 18"
bun test src/nn/linear.test.ts
bun run exercises/ch-18-embeddings.ts
```

The important checks are:

```text
same ID                    → same vector
[batch, seq]               → [batch, seq, dModel]
unused row                 → no gradient from this batch
same ID twice              → gradients are added
id outside the table       → an error, not NaN
entry b of a stacked matmul → the 2-D matmul of entry b
a shared weight            → the sum of every entry's gradient
Linear on [2, 3, 2]        → each token row as if it were alone
```

A numerical gradient check must agree with every analytic backward pass in this chapter: `gather`, `matMul` four ways (a pair of stacks, a shared matrix, four axes, and attention's `Q @ Kᵀ` through a transpose), and `Linear`'s input and weight. The checks weight the output with an uneven fixed gradient before summing, so a mix-up between rows or batch entries cannot hide behind an upstream of all ones. A shape test tells you that you produced something of the right size. Only finite differences tell you it is the right thing.

---

# Checkpoint

You should now be able to answer:

1. Why can't we feed token IDs directly to the model?
2. Why did we try one-hot, and why isn't it our final representation?
3. Why does multiplying by a one-hot vector amount to a lookup — and why not just do that multiply?
4. What is an embedding, and what is in the table before training?
5. What is `dModel`, and how is it different from `vocabSize`?
6. What does `[batch, seq, dModel]` mean?
7. Where does the loss come from, when nobody labelled the tokens?
8. A token appears twice in a batch. What does its row's gradient look like, and what would writing instead of adding give?
9. Why do the ids get no gradient, and what should an id outside the table do?
10. A tensor has shape `[2, 4, 4]`. Which axis does a `Linear` layer change, and why does it not matter which sentence a row came from?
11. What is `Bᵀ` for `B` of shape `[2, 4, 5]`? What does reversing all the axes give instead?
12. A weight is used by two batch entries. What is its gradient, and where in this chapter did you meet the same rule first?
13. Attention's `Q @ Kᵀ` is a pair of stacks, not a shared matrix. What would go wrong if one sentence's keys were shared with another's queries?

---

# The idea to carry forward

Chapter 17 gave us text → BPE → token ID. Chapter 18 turns the ID into something the neural network can work with:

```text
token ID
 ↓
lookup
 ↓
learned vector
```

So the first part of our language-model input pipeline is now:

```text
text  →  BPE  →  token IDs  →  embeddings  →  [batch, seq, dModel]
```

And the layers after it can read that shape, because a matrix multiply sees only the last two axes — every axis in front of them is a list of separate problems.

Underneath both halves of the chapter is one rule from Chapter 08, met for the third and fourth time:

```text
a value used once          →   one gradient
a value used many times    →   the sum of the gradients of every use

Ch 08    a number used twice              +=
Ch 10    a tensor copied by broadcast     sumToShape
Ch 18    a row picked by several ids      scatter-add
Ch 18    a weight shared by a batch       Σ over the leading axes
```

There is still one missing piece. The embedding tells the model **what** token is there, but not **where** it is. The vector for `low` is the same whether `low` appears at position 1 or position 20, and the transformer needs to know the difference. That's the problem Chapter 19 will solve.

---

# Next Chapter

## [Chapter 19: Positional Encoding](ch-19-positional-encoding.md)

We now have a vector for every token. Next, we'll give those vectors information about their position in the sequence so the model can distinguish `"dog bites man"` from `"man bites dog"`.
