# Chapter 18: Token Embeddings

> **Part 4 of 6 — Language Model Inputs**
>
> Build: [`src/nn/embedding.ts`](../../src/nn/embedding.ts)
>
> Tests: [`src/nn/embedding.test.ts`](../../src/nn/embedding.test.ts)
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

During training we usually process several examples together. Put `[16, 4, 22, 11]` beside a second sentence's ids, `[16, 8, 31, 11]`: two examples, four tokens each, so the ids tensor is `[batch, seq] = [2, 4]`. Embedding adds the vector dimension, taking `[2, 4]` to `[2, 4, 4]`, or `[batch, seq, dModel]`.

<div align="center">
  <img src="../assets/ch-18/batch-shapes.svg" alt="A diagram showing a batch of ids becoming a batch of vectors. On the left, an ids tensor labelled shape 2 by 4 is drawn as two rows of four amber boxes: the first row holds 16, 4, 22 and 11, the second holds 16, 8, 31 and 11, labelled e0 and e1. An arrow labelled embedding points right. On the right, an output labelled shape 2 by 4 by 4 is drawn as two stacked slabs, one per example, each slab having four rows with the id in an amber box and four red cells beside it standing for that token's four numbers. A footer reads: 2 arrow examples, 4 arrow tokens per example, 4 arrow numbers per token." />
</div>

*Figure 3: the batch keeps its two axes and gains a third.*

Read the three numbers as: 2 → examples, 4 → tokens per example, 4 → numbers per token. That's all the shape means.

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

# Build it

Implement the embedding layer in [`src/nn/embedding.ts`](../../src/nn/embedding.ts). It needs three main pieces.

**`constructor(vocabSize, dModel)`** — create `weight.shape = [vocabSize, dModel]` using small random values. The whole table is one trainable `TensorValue`.

**`forward(ids)`** — for every ID, read `weight[id]` and place that row in the corresponding output position. Input is `[batch, seq]` and output is `[batch, seq, dModel]`. The forward pass is a lookup, not a matrix multiplication.

**`parameters()`** — return `[this.weight]`. The entire embedding table is one trainable parameter.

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

## So the code is

```text
id = 16

incoming gradient
       ↓
weight.grad[16] += gradient
```

If the same ID occurs again, its gradients are added to the same row. Rows that were never used remain unchanged by this batch. This is the only genuinely new autograd pattern in this chapter.

---

# A note about integer IDs

Our `Tensor` stores values in a `Float64Array`, so an ID such as 16 arrives as a JavaScript number, not as a special integer tensor type. For lookup, treat it as an index and convert it appropriately before accessing the table. The important point is simply that token IDs are discrete labels even though our tensor storage uses floating-point numbers.

---

# Verify

```bash
bun test src/nn/embedding.test.ts
bun run exercises/ch-18-embeddings.ts
```

The important checks are:

```text
same ID            → same vector
[batch, seq]       → [batch, seq, dModel]
unused row         → no gradient from this batch
same ID twice      → gradients are added
```

A numerical gradient check should also agree with the analytic backward pass.

---

# Checkpoint

You should now be able to answer:

**Why can't we feed token IDs directly to the model?** Because IDs are labels, not meaningful numerical quantities.

**Why did we try one-hot?** It removes the fake numerical ordering.

**Why isn't one-hot our final representation?** Every pair of one-hot vectors is equally far apart, so it cannot express that some tokens are more alike than others.

**Why does multiplying by a one-hot vector amount to a lookup?** Every row but one gets multiplied by zero, so the result is just the surviving row — which means the multiply itself is unnecessary.

**What is an embedding?** A learned vector associated with each token ID, stored as one row of a `[vocabSize, dModel]` table.

**What is `dModel`, and how is it different from `vocabSize`?** `dModel` is how many numbers represent one token, chosen by the model designer. `vocabSize` is how many distinct tokens exist, chosen by BPE.

**What does `[batch, seq, dModel]` mean?** Examples × token positions × numbers per token.

**If the vectors are learned, what is in the table before training?** Random numbers. The table is created by the constructor and changed by training, not built by it.

**Where does the loss come from, when nobody labelled the tokens?** From the prediction task. The target is the next token that actually appears in the training text, which the text supplies for free.

**What happens when a token appears twice in a batch?** Both gradient contributions are added to the same row, not overwritten.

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
text  →  BPE  →  token IDs  →  embeddings
```

There is still one missing piece. The embedding tells the model **what** token is there, but not **where** it is. The vector for `low` is the same whether `low` appears at position 1 or position 20, and the transformer needs to know the difference. That's the problem Chapter 19 will solve.

---

# Next Chapter

## [Chapter 19: Positional Encoding](ch-19-positional-encoding.md)

We now have a vector for every token. Next, we'll give those vectors information about their position in the sequence so the model can distinguish `"dog bites man"` from `"man bites dog"`.
