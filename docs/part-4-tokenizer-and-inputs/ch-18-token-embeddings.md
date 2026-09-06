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

For example, `"low lower"` might become `[16, 4, 22, 11]`. That is useful for the tokenizer. But now we have a problem.

The neural network is about to receive `16`. What does 16 mean? It does not mean 16 times something, and it does not mean that token 16 is twice as meaningful as token 8. It is just a label.

So we need to turn a **token ID** into **numbers the neural network can work with**. That is what an embedding does: an embedding maps each token ID to a learned vector of numbers.

---

# Why can't we use the ID itself?

Suppose our vocabulary contains:

```text
cat   → 4
dog   → 5
zebra → 6
```

If we feed these numbers directly into a network, we are pretending that dog is slightly larger than cat, and zebra is slightly larger than dog. There is no reason for that to be true. The tokenizer assigned those IDs simply because it needed unique labels, and the same token could have received completely different IDs.

So a token ID is a **label**, not a **meaning**. We need another representation.

---

# Our first idea: one-hot vectors

A natural solution is to give every token its own position. For a vocabulary of four tokens:

```text
token 0 → [1, 0, 0, 0]
token 1 → [0, 1, 0, 0]
token 2 → [0, 0, 1, 0]
token 3 → [0, 0, 0, 1]
```

This is called **one-hot encoding**. Now there is no fake ordering — token 0 isn't smaller than token 3, they simply occupy different positions. So one-hot fixes our first problem. But it creates another.

---

# One-hot still doesn't tell us that tokens can be similar

Imagine `cat`, `dog` and `car`. A useful representation might eventually learn that `cat ≈ dog` while `cat ≠ car`. But one-hot says:

```text
cat → [1, 0, 0]
dog → [0, 1, 0]
car → [0, 0, 1]
```

Every pair is equally different. There is no room to learn that some tokens are more related than others.

We want a representation whose numbers can be learned from training. For example:

```text
cat → [ 0.2, -0.1,  0.7, 0.3 ]
dog → [ 0.1, -0.2,  0.6, 0.4 ]
car → [-0.8,  0.5, -0.2, 0.1 ]
```

We are not saying these are the correct vectors. We are saying that a learned vector gives the model room to discover useful relationships.

---

# How many numbers should one token get?

Now we need to choose the size of that vector. For this chapter, let's keep it small — `dModel = 4` — so one token might be represented as:

```text
low → [0.2, -0.1, 0.7, 0.3]
```

`dModel` simply means: how many numbers do we use to represent one token inside the model? It is a design choice. A larger value gives each token more room to be represented, but also makes later parts of the model larger. For now, remember only this:

```text
dModel = vector size of one token
```

---

# Put all the vectors in one table

Suppose we have `vocabSize = 6` and `dModel = 4`. We can keep every token vector in one matrix:

```text
W =

[token 0]  [ ... ... ... ... ]
[token 1]  [ ... ... ... ... ]
[token 2]  [ ... ... ... ... ]
[token 3]  [ ... ... ... ... ]
[token 4]  [ ... ... ... ... ]
[token 5]  [ ... ... ... ... ]
```

Its shape is `[vocabSize, dModel]`, so here `[6, 4]`. Each row belongs to one token. For example, `W[4] = [0.2, -0.1, 0.7, 0.3]` means `embedding(4) = [0.2, -0.1, 0.7, 0.3]`.

So an embedding layer is simply **a learned lookup table**.

---

# Why did we start with one-hot?

One-hot gives us a useful way to see why the lookup works. Suppose token 4 becomes a one-hot vector. If we multiply it by the table — `oneHot(4) @ W` — every row except row 4 is multiplied by zero. Only row 4 survives.

<div align="center">
  <img src="../assets/ch-18/onehot-is-lookup.svg" alt="A diagram showing a one-hot column multiplied by a six-row, four-column table W. The one-hot holds a 1 in position four, drawn as an amber box, and zeros elsewhere drawn as faint grey boxes. Beside each zero the matching row of W is faint grey, annotated times zero, all zero, discarded. Beside the 1, row four of W is drawn in bold red holding minus 0.10, 0.00, 0.10 and 0.20, annotated times one, survives. Below, an equals sign leads to an amber result row holding exactly those same four numbers, labelled which is exactly W row four. A footer reads: so the multiply can be skipped entirely, copy row four and be done." />
</div>

*Figure 1: every row but one is multiplied by zero, so the product is just that one row.*

So `oneHot(4) @ W` equals `W[4]`. The one-hot vector was useful for understanding the operation, but we don't need to construct it in code. We can go directly from ID 4 to `W[4]`, which is much cheaper than building a huge mostly-zero vector and multiplying it by the entire table.

So the forward pass is:

```text
ID
 ↓
lookup row
 ↓
embedding vector
```

---

# Connect it to Chapter 17

Chapter 17 gave us `"low lower"` → BPE → `[16, 4, 22, 11]`. Now embedding does this:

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

# One sequence

Suppose our token IDs are `[16, 4, 22, 11]`. There are four tokens, so `seqLen = 4`. If `dModel = 4`, then each token becomes a vector of length 4:

```text
[
  [ ... ... ... ... ],
  [ ... ... ... ... ],
  [ ... ... ... ... ],
  [ ... ... ... ... ]
]
```

The shape changes from `[seqLen]` to `[seqLen, dModel]` — in this example, from `[4]` to `[4, 4]`. Nothing complicated happened. We kept the four token positions and attached one vector to each position.

---

# Now add a batch

During training, we usually process several examples together. Suppose we have:

```text
[16, 4, 22, 11]
[16, 8, 31, 11]
```

There are 2 examples and 4 tokens in each example, so batch size is 2 and `seqLen` is 4. The ID tensor has shape `[2, 4]`, which you can read as `[batch, seq]`, where batch is the number of examples and seq is the number of token positions in each example.

Now embedding adds the vector dimension, taking `[2, 4]` to `[2, 4, 4]`, or `[batch, seq, dModel]`.

<div align="center">
  <img src="../assets/ch-18/batch-shapes.svg" alt="A diagram showing a batch of ids becoming a batch of vectors. On the left, an ids tensor labelled shape 2 by 4 is drawn as two rows of four amber boxes: the first row holds 16, 4, 22 and 11, the second holds 16, 8, 31 and 11, labelled e0 and e1. An arrow labelled embedding points right. On the right, an output labelled shape 2 by 4 by 4 is drawn as two stacked slabs, one per example, each slab having four rows with the id in an amber box and four red cells beside it standing for that token's four numbers. A footer reads: 2 arrow examples, 4 arrow tokens per example, 4 arrow numbers per token." />
</div>

*Figure 3: the batch keeps its two axes and gains a third.*

Read the three numbers as: 2 → examples, 4 → tokens per example, 4 → numbers per token. That's all the shape means.

---

# Where does dModel come from?

Unlike `vocabSize`, `dModel` is not chosen by BPE. BPE decides which tokens exist, so it determines `vocabSize`. The model designer decides how wide each internal token representation should be, which is `dModel`. So the two choices have different jobs:

```text
BPE:     How many different tokens do we have?    →  vocabSize
Model:   How many numbers represent each token?   →  dModel
```

For our small model, we can simply choose `dModel = 4`. Later, larger models might use much larger values. The idea stays exactly the same.

---

# Where do the embedding values come from?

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

That is exactly the same pattern as the `Linear` layer. Its weights don't start out learned either — you create a random `W` and `b`, and training turns them into learned parameters. Embedding weights are no different. The table exists from the moment the constructor runs; it is not *built* by learning, it is *changed* by learning.

During a training step, the gradient eventually reaches the embedding row that was used, and then the optimizer updates that row:

```text
embedding  →  rest of network  →  loss  →  backward()  →  gradients
```

So the embedding is learned through the same training loop we already built:

```text
forward  →  loss  →  backward  →  gradients  →  optimizer
```

---

# But learned by what?

Not by comparing tokens. Nothing in training ever asks whether the embedding of `cat` is similar to the embedding of `dog`. The embedding is trained because it participates in the **whole prediction task**:

```text
token ID  →  embedding vector  →  network  →  prediction  →  loss
                                                              ↓
     updated embedding  ←  optimizer  ←  gradient  ←  backward()
```

Suppose the training data contains `"The cat sat"`. We want the model to predict the next token, so the tokenizer converts the text into IDs, the embedding looks them up, and those vectors go through the rest of the network. Eventually the model produces probabilities for the next token:

```text
sat   0.20
ran   0.10
flew  0.05
...
```

But the training text tells us what actually came next. The real sentence was `"The cat sat"`, so the correct next token is `sat` — and *now* we can calculate the loss, which for this example is `-log(0.20)`.

The loss never asks "is the embedding of cat similar to the embedding of dog?" It asks: **did the entire model make a good prediction?**

<div align="center">
  <img src="../assets/ch-18/where-the-loss-comes-from.svg" alt="A vertical flow diagram of the very first training step, before anything has been learned. At the top is the sentence The cat sat, which splits into an amber box holding input cat, labelled the word before, and a green box holding target sat, labelled the word that actually followed. An arrow leads down from the input to a row of four red boxes holding the random numbers plus 0.0188, minus 0.0279, minus 0.0136 and plus 0.0074, annotated random numbers, this row has learned nothing at all yet. That feeds a blue box labelled rest of the network, which produces a bar chart headed what the model thinks comes next, with six near-equal bars for cat, dog, car, sat, ran and drove, each about 0.167, the bar for sat outlined in green, annotated every word gets about one sixth, the model has no idea, and that is fine. Below is an amber box reading loss equals minus the natural log of 0.167 equals 1.7913, noted as exactly the loss of a model that knows nothing since the natural log of 6 is 1.7918. A dashed red arrow labelled backward runs back up the right-hand side to the row, and beneath are the gradient that reaches that row, minus 0.1123, plus 0.4184, minus 0.5356 and plus 0.5735, and the row after one optimizer step, plus 0.0688, minus 0.0779, plus 0.0364 and minus 0.0426. A footer reads: nothing compared cat with dog, the only question asked was, did the model predict the next word?" />
</div>

*Figure 4: one real training step, before anything is learned. The model spreads its guess evenly, and `-ln(0.167) = 1.7913` — which is `ln(6)`, the exact loss of a model that knows nothing.*

Then how does `cat`'s embedding get updated? This is where backpropagation becomes beautiful. The gradient travels back along the same path the forward pass took, and eventually reaches the row corresponding to `cat`. Then the optimizer changes that row. The embedding is learned **indirectly, through the prediction task**.

---

# So who provides the labels?

You might object that there is no labelled data here. For language-model training there really is a target, even though it does not look like a traditional labelled dataset such as `image → cat`. The text itself supplies it. A single sentence gives us several training examples:

```text
input          target

"The"          "cat"
"The cat"      "sat"
```

The target is simply **the next token that actually appears in the training text**, so language-model training creates its own labels from the sequence. This is called **self-supervised learning**. Nobody has to hand-label `"The cat" → "sat"`, because the original text already tells us that.

---

# Two different training processes

It is worth separating the two trainings in this course, because they happen at different stages and learn different things.

```text
BPE training                    Neural-network training
      ↓                                   ↓
vocabulary + merge rules        embedding vectors + weights
```

The tokenizer's mapping, `"cat" → 27`, is fixed once BPE training finishes in Chapter 17 and never changes again. The embedding's mapping, `27 → vector`, is learned during neural-network training and keeps changing for as long as the model trains.

---

# Watch one row learn

Suppose the input contains token 16. Forward:

```text
16
 ↓
W[16]
 ↓
[0.03, -0.01, 0.02, 0.01]
```

After backpropagation, suppose that row receives `[-0.2, 0.1, 0.3, -0.1]`. Then the optimizer performs the same kind of update it performs on every other parameter:

```text
W[16]  ←  W[16] - learningRate × gradient
```

So embeddings are not special because they learn differently. They are special because their forward operation is a lookup rather than an ordinary arithmetic expression.

---

# What happens to rows we didn't use?

Suppose this batch contains `[16, 4, 22, 11]`. Only rows 16, 4, 22 and 11 were looked up. The other vocabulary rows did not participate in this forward pass, so they receive no gradient from this batch. Conceptually:

```text
row 4   ← gradient
row 11  ← gradient
row 16  ← gradient
row 22  ← gradient

other rows
        ← no gradient from this batch
```

This is one of the reasons the embedding backward pass is different from an ordinary matrix operation.

---

# What if the same token appears twice?

Consider `[16, 4, 16, 11]`. Token 16 was used twice, so its row receives two gradient contributions:

```text
gradient from position 1
        +
gradient from position 3
        ↓
      W[16].grad
```

We must add them — `W[16].grad += gradient1` then `W[16].grad += gradient2` — not overwrite one with the other. This is a **scatter-add**.

<div align="center">
  <img src="../assets/ch-18/scatter-add.svg" alt="A four-frame animation of the embedding backward pass for ids 2, 5 and 2 on a six-row, three-column gradient table with an upstream gradient of all ones. The first frame is headed before backward, weight dot grad is all zeros, and shows all six rows holding 0.00 in faint grey. The second frame is headed output position 0 came from id 2, add one one one into row 2, and row 2 turns red holding 1.00 1.00 1.00 marked used once. The third frame is headed output position 1 came from id 5 and row 5 turns red holding 1.00 1.00 1.00 while row 2 stays amber. The fourth frame is headed output position 2 came from id 2 again and row 2 turns red holding 2.00 2.00 2.00 marked used twice so the two gradients add. Rows 0, 1, 3 and 4 stay grey at 0.00 throughout, marked never looked up, stays zero. A footer reads: a row nobody looked up gets no gradient at all so the optimizer leaves it alone, and this is why the backward pass is a scatter-add and not a scatter-assign." />
</div>

*Figure 5: row 2 is looked up twice and ends at 2.00, while untouched rows stay at zero.*

The useful mental picture is:

```text
forward:                    backward:

ID                          gradient
 ↓                           ↓
gather a row                scatter-add into that row
```

---

# Why does this create similarity?

This is the interesting part about learned embeddings. At the beginning, there is no useful relationship between the rows — `cat`, `dog` and `zebra` are all just random vectors, and the model knows nothing about their meanings. Nobody tells it that `cat ≈ dog`.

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

The forward pass was easy: ID → row. The backward pass must answer: which row produced this output? The answer is already in the input IDs — but it is worth deriving rather than asserting, because every property we claimed earlier falls out of a single line of algebra.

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

# A note about integer IDs

Our `Tensor` stores values in a `Float64Array`, so an ID such as 16 arrives as a JavaScript number, not as a special integer tensor type. For lookup, treat it as an index and convert it appropriately before accessing the table. The important point is simply that token IDs are discrete labels even though our tensor storage uses floating-point numbers.

---

# Build checklist

Implement `constructor(vocabSize, dModel)`, `forward(ids)` and `parameters()`, and make sure the backward pass routes each gradient to the selected row and adds gradients when a row is used more than once.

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

Make sure these ideas are clear:

**Why can't we feed token IDs directly to the model?** Because IDs are labels, not meaningful numerical quantities.

**Why did we try one-hot?** It removes the fake numerical ordering.

**Why isn't one-hot our final representation?** It is large and gives every token an equally separate representation.

**What is an embedding?** A learned vector associated with each token ID.

**What is dModel?** The number of values used to represent one token.

**What does `[batch, seq, dModel]` mean?** Examples × token positions × numbers per token.

**How does an embedding learn?** The rows used by the batch receive gradients and are updated by the optimizer.

**If the vectors are learned, what is in the table before training?** Random numbers. The table is created by the constructor and changed by training, not built by it.

**Where does the loss come from, when nobody labelled the tokens?** From the prediction task. The target is the next token that actually appears in the training text, which the text supplies for free.

**What happens when a token appears twice?** Both gradient contributions are added to the same row.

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
