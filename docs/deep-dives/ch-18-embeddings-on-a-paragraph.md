# Guided Lab — Training an embedding table on a paragraph

> Extends [Chapter 18: Token Embeddings](../part-4-tokenizer-and-inputs/ch-18-token-embeddings.md)
>
> Run it: `bun run exercises/deep-dive-embedding-paragraph.ts`

Chapter 18 trained a table on six words, chosen so that two of them — `cat` and `dog` — were always followed by the same two words. After four hundred steps, their rows in the table were nearly identical. That was useful, but it hid the program that made the rows move.

This is a guided lab for building that program yourself. The paragraph is a **small controlled corpus**, written with animal and vehicle scenes so the experiment has a signal worth measuring. The model never receives those category labels: its only supervision is which words occurred near each other.

The point is not to make a research claim from 240 words. The point is to trace one real learning path:

```text
(centre word, nearby word)
        ↓
embedding lookup → vocabulary scores → cross-entropy loss
        ↓
backward → scatter-add into the centre word's embedding row
        ↓
Adam changes the table
```

By the end, you should be able to explain why repeated centre words add their gradient contributions, why the loss starts *near* `ln(vocabSize)`, and why words with similar contexts can end up with similar rows.

## The route through this lab

Do the stages in order. Do not start with the 87-word results or the PCA picture — those are applications of the mechanism, not the mechanism itself.

1. **Build pairs on five words.** Verify by hand that `a b c b a` with a window of 1 produces eight directed pairs.
2. **Build pairs for the paragraph.** Only then check the useful invariants: 954 pairs with every word and 480 after removing words occurring 12+ times.
3. **Train.** Assemble the same five-line loop from Chapter 15, and confirm that both the embedding and output head are passed to Adam.
4. **Read the table.** Use cosine similarity to compare a few rows and measure `within − across`; the top neighbour alone is not evidence.
5. **Optional extensions.** PCA, multiple random reruns, clustering, and changing the frequency cutoff come after the core lab works.

Here is the paragraph. Read it once, the way you would read any paragraph:

```text
The dog sleeps in the garden every afternoon. The cat sleeps on the warm wall
beside it. A bird sleeps in the tall tree above them both. In the morning the
dog runs across the field, and the cat runs along the fence, while the bird
flies over the river. The dog eats bread from the table. The cat eats fish
from a bowl. The bird eats seeds from the ground. At night the dog is quiet,
the cat is quiet, and the bird is quiet too.

The red car drives along the road past the garden. A blue bus drives through
the town every hour. The old train drives beside the river and over the
bridge. The car carries two people to the city. The bus carries many people
to the town. The train carries goods to the harbour. The car is fast, the bus
is slow, and the train is very fast. The driver stops the car near the wall.
The driver stops the bus near the tree. The driver stops the train near the
bridge.

The child watches the dog and the cat from the window. The child watches the
car and the bus from the door. The child likes the bird and the train best of
all, because the bird sings and the train sounds like thunder. Every evening
the child walks home along the road, past the garden, over the bridge, and
beside the river.
```

Notice what it does *not* do. It never says a dog is an animal, or that a car is a vehicle, or that a dog and a cat have anything in common. There is no label anywhere in this text. A human reader groups `dog`, `cat` and `bird` together anyway, because sentences about animals share a certain shape. The question this deep dive asks is whether an embedding table — which reads the paragraph one word at a time and has no idea what a dog is — ends up making the same grouping, purely from which words sit near which.

---

## Words we'll use here

| word | meaning |
|---|---|
| **skip-gram** | the training task: for every word in the text, try to predict the words sitting near it |
| **window** | how many words on either side count as "near" — a window of 2 means two words before and two after |
| **cosine similarity** | one number describing how aligned two rows of the table are, ignoring their size — 1 means same direction, 0 means no directional alignment, −1 means opposite directions |
| **PCA** | short for principal component analysis: a way to flatten many numbers per word down to two, so the table can be drawn on a page |

Only the first two are needed to understand the training itself. The other two show up later, once the table is trained and we want to look at what it learned.

---

## The corpus, and the two decisions before any training

The paragraph above is three short scenes: some animals in a garden, some vehicles on a road, and a child watching both. Animals get their own verbs (`sleeps`, `runs`, `eats`), vehicles get theirs (`drives`, `carries`, `stops`), and the scenery — `garden`, `road`, `river`, `bridge` — is shared between them.

**Decision one: words, not BPE.** Chapter 17 built a byte-pair tokenizer, and this deliberately does not use it. The question here is what a *word's* row learns, and BPE would split `carries` into pieces whose neighbour lists mean nothing to a reader. A real model uses BPE. This is a microscope, not a model.

**Decision two: skip-gram, with a window of 2.** Take the second sentence above — `"The cat sleeps on the warm wall"` — and centre on the word `sleeps`:

```text
  ... The cat sleeps on the warm ...

  centre "sleeps"  →  nearby words "the", "cat", "on", "the"
```

Two words before, two words after — that is the whole window. Do this for every word in the paragraph and the result is **954 (centre, nearby-word) pairs**. That is the entire supervision. Nobody writes down that `cat` and `dog` are similar; the pairs only ever record which word sat next to which.

### Where 87 comes from

87 is not a number anyone chose. It is a count: lowercase every word in the paragraph above, strip the punctuation, and keep each distinct spelling once — exactly what Chapter 16's `buildVocab` did with `"hello world"`, just on a longer text. Run that over the paragraph and 87 distinct words come out the other end. You can check it yourself: count `the`, `dog`, `cat`, `bird`, `car`, `bus`, `train`, `garden`, `road`, `river`, `bridge`, and so on through every spelling that appears — or run the exercise, whose first printed line is `240 words, 87 distinct`.

That count becomes the model's `vocabSize`. Whatever the paragraph happens to contain, the model has to have exactly one row, and later exactly one output slot, for each distinct word in it — no more, no fewer.

### Why the model has two layers pointing in opposite directions

A single word has to travel through two shape changes before it can be scored, and the two layers exist for two different jobs:

```text
"cat"
  ↓  tokenize() already assigned this word an id, one of the 87
id 12                                    ← ONE number: a label, not a meaning
  ↓  Embedding(87, 16) — look up row 12 of an [87, 16] table
[ 16 numbers ]                           ← the row Chapter 18 calls this word's vector
  ↓  Linear(16, 87) — turn those 16 numbers into a score for EVERY word
[ 87 numbers ]                           ← one score per vocabulary word: "is this the neighbour?"
  ↓  softmax + cross-entropy
a probability for every one of the 87 words, compared against which one really was there
```

`Embedding(87, 16)` takes a single id and hands back 16 numbers — exactly the lookup Chapter 18 built, with `vocabSize = 87` and `dModel = 16` (16 is simply the size chosen for this exercise; the "What this does not show" section further down asks whether that choice was even reasonable). `Linear(16, 87)` then does the *reverse* shape change: it takes those 16 numbers and turns them into 87 numbers, one for every word the model could possibly guess next. It has to end at 87, not start there, because the question being asked is "given what I know about the centre word, how likely is each of the 87 possible neighbours?" — and there is no way to ask that question with fewer than 87 answers to choose from.

So the two layers are not doing the same job twice. The embedding answers *what does this word look like*; the head answers *given that, what word is probably nearby*.

### What the two parameter counts actually count

`Embedding(87, 16)` is a table with 87 rows and 16 numbers per row — nothing more than `87 × 16 = 1,392` numbers, one full row per vocabulary word.

`Linear(16, 87)`, by Chapter 13's construction, is a weight matrix of shape `[outputDim, inputDim] = [87, 16]` — another `87 × 16 = 1,392` numbers, one weight connecting every one of the 16 incoming numbers to every one of the 87 possible output words — plus one **bias** number for each of the 87 outputs, `87` more. `1,392 + 87 = 1,479` — the "in the head" figure.

---

## Stage 4 reference result: train on everything

```text
  954 pairs, 600 steps

  loss  4.466  →  2.377          a uniform guess scores ln(87) = 4.466
```

It learns. Starting near the uniform-guess line and falling to 2.377 means the model has genuinely picked up which words follow which. (The random initial weights make the first loss close to `ln(87)`, not guaranteed to equal it exactly.) So what is in the table?

```text
  dog    ->  field 0.56   bird 0.56   at 0.51
  cat    ->  fence 0.59   bread 0.54  seeds 0.53
  bird   ->  sings 0.60   dog 0.56    fence 0.56
  car    ->  child 0.56   bus 0.53    slow 0.49
  bus    ->  driver 0.55  car 0.53    slow 0.47
  train  ->  red 0.51     through 0.51  all 0.51
```

This is the first thing worth being honest about. **The individual neighbour lists are mostly junk.** `dog`'s closest word is `field`, because the paragraph says "the dog runs across the field" exactly once. `cat`'s is `fence`. `train`'s is `red`, a word that describes the car. These are co-occurrence accidents, not meaning — with 240 words, a single sentence is enough to dominate a row.

But look past the top-1 entries and something survives: `bird` finds `dog`, `car` finds `bus`, `bus` finds `car`. So measure it properly, over the whole group rather than one lucky pair.

### How "within" and "across" are actually built

There are three animal words, so there are exactly three ways to pick two *different* ones: `(dog,cat)`, `(dog,bird)`, `(cat,bird)`. Average the cosine of those three pairs and that is how similar the animals are to each other. Do the same for the three vehicles — `(car,bus)`, `(car,train)`, `(bus,train)` — and average those. `within` blends the two group scores into one number.

`across` is built the same way, but on the pairs that cross the groups: every animal paired with every vehicle, `3 × 3 = 9` pairs — `(dog,car)`, `(dog,bus)`, `(dog,train)`, `(cat,car)` … all nine — averaged into one number.

Remember what a cosine actually measures: 1 means two rows point in exactly the same direction, 0 means they have nothing in common, and a negative number means they point opposite ways.

```text
  within   (the two groups' self-similarity, blended together)   0.490
  across   (every animal paired with every vehicle, averaged)    0.160
                                                                  -----
  gap      within - across                                       0.330
```

0.49 is nowhere near "identical" — Chapter 18's rigged example reached 0.9998 — but it is a long way from 0.16, which is what animals score against vehicles. Animals really are closer to animals than to vehicles.

(One honest note: `within` here is the animals' own three-pair average and the vehicles' own three-pair average, *already blended into a single number* — 0.490 is not both groups independently scoring exactly the same. The "How much of this survives a rerun?" section further down shows the two groups measured separately, and they are usually not equal to each other.)

That gap is the actual result, and it is not an artifact of one run — see the last section.

---

## Why the picture is blurry

Before fixing anything, look at which words the paragraph actually uses most.

<div align="center">
  <img src="../assets/deep-dives/paragraph-frequency.svg" alt="A horizontal bar chart of the eight most frequent words in the 240-word paragraph. The bar for the word the is far longer than any other at 63 occurrences, drawn in red and labelled 26% of every word in the paragraph. Below it, and appears 9 times, then bird, is and train at 6 each, then dog, cat and from at 5 each, all drawn as short blue bars. A footer reads that every two-word window contains it, so it says nothing about which word is at the centre, and it sits on one side of 474 of the 954 training pairs, and that run B simply refuses to train on it." />
</div>

*Figure 1: one word is a quarter of the corpus.*

`the` occurs **63 times in 240 words** — a quarter of every word you read in the paragraph. Now think about what that does to the pairs. With a window of 2, a word gets paired with `the` whenever `the` sits within two positions of it, and in this paragraph almost every word has one that close. So `the` ends up as a nearby word for almost every centre word.

You can count exactly how much of the training that is. Remove every pair with `the` on either side and the 954 pairs drop to 480 — so **474 pairs, half of everything the model trains on, involve `the`.**

That would be fine if those pairs taught the model something discriminative. They teach relatively little. Ask "which word sits near `cat`?" and `the` is a correct answer — but it is also a correct answer for `dog`, `car`, `river` and nearly everything else. A neighbour that shows up beside nearly every word does little to distinguish *which* word is at the centre.

It does real damage, too, not just wasted effort. Because almost every word shares `the` as a neighbour, training nudges almost every row a little toward the same place, so every pair of words picks up a small similarity for free, whether they are related or not. word2vec handles this by **subsampling** — training on very common words less often. Here one word causes nearly all the trouble, so you can use a much blunter fix: stop training on it altogether.

---

## Optional extension: refuse to train on `the`

Remove every pair with `the` on either side, and train a fresh table on the **480 pairs** that remain.

<div align="center">
  <img src="../assets/deep-dives/paragraph-training.svg" alt="A line chart of cross-entropy loss over 600 training steps for two runs. A dashed amber horizontal line marks ln(87) equals 4.466, labelled a uniform guess. Both curves start on that line. The blue curve, run A trained on all 954 pairs, falls steeply in the first fifty steps and flattens at 2.377. The red curve, run B trained on the 480 pairs remaining after the word the is dropped, falls faster and flattens lower at 1.798. A footer states that the two curves are not comparable because B is scored on a different, smaller set of pairs." />
</div>

*Figure 2: both runs leave the uniform line immediately. The two curves cannot be compared with each other.*

Your first instinct will be to compare the two losses. Run B ends at 1.798, run A at 2.377, so run B looks better. **That comparison doesn't hold.** A loss is an average over the pairs a model is scored on, and these two runs are scored on *different* pairs. Run B never has to predict `the` at all — and those were exactly the pairs where no answer could ever be certain. It was handed an easier exam, so its lower score means nothing. What the two curves *do* tell you is that both leave the uniform-guess line, which means both runs learned something.

To compare the runs fairly, measure the one thing they share — the table itself — using the same `within`, `across` and `gap` you just learned to build:

```text
              pairs    within   across    gap
  run A         954     0.490    0.160   0.330
  run B         480     0.310    0.085   0.225
```

Here is the part that surprises most people. You would expect removing `the` to push animals and vehicles further apart, so the gap should grow. **It doesn't — it shrinks slightly, from 0.330 to 0.225.**

Look at which number moved instead: `across` fell from 0.160 to 0.085 (and over the eight runs in the last section, from about 0.19 to about 0.05). That is the free similarity from the shared `the` neighbour disappearing. In run A, even an animal and a vehicle scored about 0.16 against each other, simply because both sat next to `the` so often. In run B, unrelated words score close to zero — which is what "unrelated" ought to mean.

So dropping `the` doesn't widen the separation. It moves the whole scale down, so that **zero actually means unrelated**. That, measured, is what "subsampling helps" really means.

---

## Optional extension: the table, flattened

Each word's row has sixteen numbers, and there is no way to draw sixteen dimensions on a page. So flatten it: first subtract the mean row, then find the two directions along which the centred rows spread out the most, and draw only those two.

That flattening is what **PCA** does, and the way this exercise computes it — **power iteration** — is worth seeing once, because it needs no library. Multiply a random direction by how spread-out the data is along it, over and over, and it converges on the single direction with the most spread. Subtract that direction back out and repeat, and the result is a second direction, perpendicular to the first, carrying whatever spread is left. Two directions, about twenty lines of code, no linear-algebra library anywhere in this course.

<div align="center">
  <img src="../assets/deep-dives/paragraph-map.svg" alt="A scatter plot of all 87 vocabulary words placed by their first two principal components. Most words are small faint grey circles. Three green circles labelled dog, cat and bird sit together in one region of the plot, and three red circles labelled car, bus and train sit apart from them in another. A legend marks animals in green, vehicles in red, and the other 81 words in grey, and the corner notes within minus across equals 0.23." />
</div>

*Figure 3: 87 words placed by PCA. Nothing labelled them.*

The two families land in different places. Bear in mind what a flattening costs: two directions out of sixteen, so words that look close on the page may be far apart in the table, and the axes mean nothing in particular. The picture is a sanity check on the numbers above, not evidence in its own right.

---

## Optional extension: how much survives a rerun?

Every number so far came from a single training run, and training starts from random numbers: `randn` fills the table with fresh random values every time you run the exercise. Nothing here is **seeded** — nothing fixes those random numbers so they come out the same on each run. So it is fair to ask whether the result was just luck.

Here is the same experiment run eight times. This time `within` is split back into its two halves, so you can see the animals and the vehicles separately:

```text
  run A                    mean     min      max
    within animals        0.499   0.484    0.530
    within vehicles       0.453   0.398    0.492
    across                0.185   0.068    0.245

  run B
    within animals        0.364   0.310    0.422
    within vehicles       0.331   0.252    0.403
    across                0.054  -0.044    0.114
```

Every individual number moves by a third or more from run to run. But one thing held every single time: **in all sixteen runs — eight of A and eight of B — the animals were closer to each other than to the vehicles, and so were the vehicles.** You can check that from the table alone: even the *lowest* within score in each block is higher than the *highest* across score. That is the finding you can trust.

There is a lesson here about how to measure it, too. A natural first idea is to report `within ÷ across` — "animals are five times more similar to each other than to vehicles" sounds like a strong result. Try it on run B and it falls apart: `across` sits near zero, sometimes just below it, and dividing by a number close to zero produces wild answers. Over the eight runs that ratio swung from **−24 to +12**, while the `gap` stayed between 0.21 and 0.43. Whenever the number you would divide by can land near zero, subtract instead.

---

## What this does not show

**240 words is nothing.** word2vec was trained on billions. The reason the neighbour lists read like noise is not a bug in the code — it is the sample size. Every rare word here appears once or twice, and one sentence decides its row.

**No analogies.** The `king − man + woman ≈ queen` behaviour needs a vocabulary with many examples of each relationship. There is exactly one of everything here.

**The groups were chosen in advance.** The exercise decides up front that `{dog, cat, bird}` and `{car, bus, train}` are the groups, and then measures whether they separated. That is a fair test of one specific guess, but it is not the same as the table *discovering* the categories on its own — a stronger experiment would group all 87 rows by similarity and see what falls out.

**`dModel = 16` for 87 words is generous.** Roughly one dimension per five words, where a real model has one per few thousand. The table has more room to memorise than to generalise.

---

## What it does prove about the library

Everything in this run is code from earlier chapters, composed without special-casing: `Embedding` from Chapter 18, `Linear` from Chapter 13, `crossEntropyFromLogits` from Chapter 12, `Adam` from Chapter 14, and the training loop from Chapter 15. The gradient path runs from a scalar loss, back through a matrix multiply, into a scatter-add over table rows, and the numbers that come out the far end are not noise.

The scatter-add in particular gets a real workout here that the chapter's tests do not give it. `the` appears 63 times in the raw paragraph, but each occurrence becomes several directed skip-gram pairs: it is the centre of **249** of the 954 input pairs. Its embedding row therefore accumulates 249 contributions in one backward pass. If the backward assigned instead of adding, that row would train on only its final occurrence and every result on this page would be different.

---

## Things to try

1. Change `WINDOW` from 2 to 5 and watch the neighbour lists get worse, not better. A wider window on a short corpus mostly adds noise.
2. Set `CUTOFF` to 6 so `and`, `is` and `train` are dropped too. The across-group similarity falls further, but so does the vocabulary you can measure.
3. Replace the paragraph with 250 words of your own, keeping two families of words with distinct verbs. Does the split still appear?
4. Cluster all 87 rows by cosine similarity rather than testing the two groups you already chose, and see whether the categories fall out on their own.
5. Train with `dModel = 2` and plot the rows directly, with no PCA at all. The structure will be worse — but you will be looking at the table itself rather than a shadow of it.

---

## Further reading

- [Mikolov et al., 2013 — Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) — the skip-gram objective this uses, at the scale it needs.
- [Mikolov et al., 2013 — Distributed Representations of Words and Phrases](https://arxiv.org/abs/1310.4546) — introduces the frequent-word subsampling that run B does bluntly, and negative sampling, which replaces the 87-way softmax when the vocabulary is large.
- [Chapter 18 — Token Embeddings](../part-4-tokenizer-and-inputs/ch-18-token-embeddings.md) — the lookup, the scatter-add, and where the loss comes from.
