# Chapter 20: LayerNorm & Dropout

> **Part 4 of 6 — Tokenizer & Inputs**
> Source: [`src/nn/layernorm.ts`](../../src/nn/layernorm.ts) · [`src/nn/dropout.ts`](../../src/nn/dropout.ts)
> Tests: [`src/nn/transformer.test.ts`](../../src/nn/transformer.test.ts)
> Exercise: [`exercises/ch-20-layernorm-dropout.ts`](../../exercises/ch-20-layernorm-dropout.ts)

---

## Learning Goals

By the end of this chapter you can:

- Implement LayerNorm: per-token mean/variance with learnable `γ`, `β`.
- Implement inverted Dropout: zero a fraction `p` and scale the rest by `1/(1−p)`.
- Switch Dropout between training (active) and evaluation (no-op).
- Place LayerNorm in pre-norm position inside a transformer block.
- Identify which axes LayerNorm reduces over (the last one) versus BatchNorm.

---

## Intuition First

Activations inside a deep network drift in scale over training; LayerNorm forces every token's feature vector back to mean 0 and variance 1, then lets the network re-stretch with learnable `γ`/`β`. It is the thermostat of the network.

Dropout is the opposite: it deliberately injects noise during training by zeroing random units. The network learns redundant pathways; at evaluation time we use the full network and trust the redundancy.

---

## Mental Model

```text
  LayerNorm (per token):
      μ = mean(x, axis=-1)
      σ² = var(x, axis=-1)
      x̂ = (x − μ) / √(σ² + ε)
      y  = γ · x̂ + β

  Dropout (inverted, training):
      mask = bernoulli(1 − p)
      y    = (x · mask) / (1 − p)
  Dropout (eval):
      y    = x
```

---

## Concepts

### Layer Normalization

**The Problem:** As data flows through many layers, the distribution of activations shifts.
Early layers update their weights, changing what they output, which shifts the distribution
that later layers receive as input. Each layer has to constantly re-adapt to its input
distribution — this is called **internal covariate shift**. It slows training.

**BatchNorm** (used in CNNs): normalizes each feature across the batch dimension.
Problem: doesn't work well for variable-length sequences (different tokens in different
batch positions), and requires large batches.

**LayerNorm** (used in transformers): normalizes each token's feature vector independently.
For each position `[batch, seq, :]`, normalize over the `dModel` dimension:

$$\mu = \frac{1}{d} \sum_{i=1}^{d} x_i \qquad \sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2$$

$$\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \varepsilon}}$$

$$y_i = \gamma \hat{x}_i + \beta$$

Where:
- $\mu, \sigma^2$ are computed independently for each token (each row of `[batch, seq, dModel]`)
- $\varepsilon = 10^{-5}$ prevents division by zero
- $\gamma \in \mathbb{R}^d$ (scale parameter, initialized to 1) — learnable
- $\beta \in \mathbb{R}^d$ (shift parameter, initialized to 0) — learnable

After normalization, $\hat{x}$ has mean 0 and std 1. Then the learnable $\gamma, \beta$
allow the network to rescale and shift: the normalization is undoable if the network wants
to. This preserves the network's representational capacity while improving optimization.

<!-- The section below was written in December 2026 in the Chapter 17/18 style, when Chapter 18a was merged
     into Chapter 18. The six operations are already implemented in src/autograd/grad.ts and tested in the
     Ch 20 blocks of src/autograd/grad.test.ts. The rest of this chapter is the original draft: keep this
     section when the chapter is rewritten. -->

### The six graph operations underneath

LayerNorm rescales every token to mean 0 and spread 1. For one token with features `[1, 2, 3, 6]` it goes:

```text
x                      [  1     2    3    6 ]
mean                   3
x − mean               [ −2    −1    0    3 ]
variance               the mean of the squares:  (4 + 1 + 0 + 9) / 4  =  3.5
√variance              1.870829
(x − mean) / √var      [ −1.069045   −0.534522   0   1.603567 ]
```

(LayerNorm adds a small ε under the root. With ε = 1e-5 these numbers move only in the sixth decimal place: −1.069043 instead of −1.069045.)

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

#### Subtraction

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

#### Division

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

#### exp and log

`exp`: `[0, 1, 2]` → `[1, 2.718282, 7.389056]`, and the gradient is the same three numbers. `eˣ` is its own derivative, so the backward reuses `out.data`, exactly as Chapter 08's scalar version did.

`log`: `[1, 2, 4]` → `[0, 0.693147, 1.386294]`, gradient `1/x = [1, 0.5, 0.25]`. It reads the input — `4` gives `0.25` — and never the output `1.386294`. Composed, `log(exp(x))` must have gradient exactly 1 everywhere, because `(1/eˣ)·eˣ = 1`.

These two do not go into the transformer route directly. Softmax (Chapter 11) and `logSumExp` (Chapter 12) are already primitives of their own, each with one hand-written backward. `exp` and `log` complete the set: with them a formula can be built from parts and differentiated with no new backward at all. This chapter's exercise does exactly that — it rebuilds `logSumExp` from `sub`, `exp`, `sum` and `log` and checks it against Chapter 12's primitive.

#### sqrt and pow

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

### Pre-Norm vs Post-Norm

The original transformer (2017) used **Post-Norm**: apply LayerNorm after the residual:
```
x = LayerNorm(x + sublayer(x))
```

Modern transformers (GPT-2 and all successors) use **Pre-Norm**: apply LayerNorm before:
```
x = x + sublayer(LayerNorm(x))
```

Pre-Norm is more stable at the start of training and doesn't require warm-up learning rate
schedules. We implement pre-norm.

### Dropout

During training, randomly set each activation to 0 with probability $p$ (the "drop rate").
Scale the remaining activations by $\frac{1}{1-p}$ to preserve the expected value.

$$\text{Dropout}(x_i) = \begin{cases} 0 & \text{with probability } p \\ \frac{x_i}{1-p} & \text{with probability } 1-p \end{cases}$$

This is **inverted dropout** — the scaling happens during training (not inference).
At inference time, no dropout is applied and no scaling is needed.

**Why does dropout help?**
It forces the network to not rely on any single neuron. Each training step uses a
different random subset of neurons. The network learns redundant representations —
multiple pathways to the same answer. This prevents memorization (overfitting).

Typical dropout rates: 0.1 for transformers (drop 10% of activations).

**Important:** Dropout must be disabled at inference time. Your `Dropout` class needs
a `training` flag.

---

## What to Implement

| Symbol | Description |
|--------|-------------|
| `class LayerNorm` | Constructor: `(dModel, eps?)`. Learnable `gamma`, `beta`. |
| `LayerNorm.forward(x)` | Normalize last dimension; apply gamma and beta. Returns `Value`. |
| `LayerNorm.parameters()` | Returns `[this.gamma, this.beta]`. |
| `class Dropout` | Constructor: `(rate)`. Has `training` flag. |
| `Dropout.forward(x)` | Apply inverted dropout during training; identity during eval. |
| `Dropout.train()` | Enable training mode. |
| `Dropout.eval()` | Disable dropout (eval mode). |

---

## TypeScript Hints

```typescript
export class LayerNorm {
  dModel: number;
  eps: number;
  gamma: Value;   // scale: shape [dModel], initialized to ones
  beta: Value;    // shift: shape [dModel], initialized to zeros

  constructor(dModel: number, eps = 1e-5) {
    this.dModel = dModel;
    this.eps = eps;
    this.gamma = new Value(ones([dModel]));   // ones from Ch 02
    this.beta  = new Value(zeros([dModel])); // zeros from Ch 02
  }

  // x: [batch, seq, dModel] (or any shape where last dim = dModel)
  forward(x: Value): Value {
    // Normalize over the last axis (dModel dimension)
    // Each token vector is normalized independently
    const lastAxis = x.data.ndim - 1;
    const mu    = mean(x.data, lastAxis, /* keepDims= */ true);   // Ch 05
    const diff  = sub(x.data, mu);                                 // Ch 03
    const var_  = mean(mul(diff, diff), lastAxis, /* keepDims= */ true);
    const std_  = sqrt(addScalar(var_, this.eps));                 // Ch 06

    // Normalized: xHat = (x - mu) / sqrt(var + eps)
    const xHat = div(diff, std_);

    // Scale and shift: y = gamma * xHat + beta  (broadcast gamma/beta over batch+seq)
    const scaled = mul(xHat, this.gamma.data);
    const shifted = add(scaled, this.beta.data);

    // Wrap in Value for autograd
    const out = new Value(shifted, [x, this.gamma, this.beta], "layernorm");
    // ... set _backward
    return out;
  }

  parameters(): Value[] {
    return [this.gamma, this.beta];
  }
}

export class Dropout {
  rate: number;
  isTraining: boolean = true;

  constructor(rate: number) {
    this.rate = rate;
  }

  forward(x: Value): Value {
    if (!this.isTraining || this.rate === 0) return x;  // identity in eval mode

    // Create a random binary mask (1 = keep, 0 = drop), scaled by 1/(1-rate)
    const scale = 1 / (1 - this.rate);
    const maskData = x.data.data.map(() => Math.random() > this.rate ? scale : 0);
    const mask = createTensor(maskData, x.data.shape);

    // Element-wise multiply: zero out dropped activations, scale up the rest
    return x.mul(new Value(mask));
  }

  train(): void { this.isTraining = true; }
  eval():  void { this.isTraining = false; }
}
```

---

## Common Pitfalls

- Normalising over the batch axis (that's BatchNorm) instead of the feature axis.
- Forgetting `ε` inside `√` — variance can be exactly 0 for a constant token.
- Scaling dropout output by `(1 − p)` instead of dividing — back-to-front; inverted dropout *divides*.
- Leaving dropout active during validation; loss looks much worse than it really is.
- Skipping `γ`/`β` parameters; the network needs to be able to undo the normalisation.

---

## How to Verify

Run the tests and the exercise. Both should pass cleanly with no warnings:

```bash
bun test src/nn/transformer.test.ts
```
```bash
bun run exercises/ch-20-layernorm-dropout.ts
```

---

## Self-Check Questions

1. LayerNorm on `x = [1, 3, 5, 7]` (single token, `dModel=4`): compute $\mu$, $\sigma^2$,
   and the normalized output $\hat{x}$ by hand. Does $\hat{x}$ have mean 0 and std 1?
2. Why does LayerNorm use the last axis (dModel) while BatchNorm uses the batch axis?
3. Dropout with `rate=0.3` on 10 neurons: on average, how many survive? What is the
   scale factor applied to survivors? Why?
4. If you forget to call `model.eval()` before inference, what goes wrong with dropout?
   Does the model give consistent predictions on the same input?
5. A transformer has 12 layers. Each has 2 LayerNorm operations (one before attention,
   one before FFN). How many `gamma` and `beta` parameter vectors are there in total?

---

## End of Part 4

All the language model input machinery is in place:
- Text → token IDs (Ch 16, 16)
- Token IDs → embeddings (Ch 18)
- Embeddings → embeddings + position (Ch 19)
- Normalization + regularization (Ch 20)

One piece remains before attention: mask semantics. Padding masks, causal masks, and
additive attention masks must be precise before the model can safely ignore padding and
future tokens.

---

## Further Reading

- [Ba, Kiros, Hinton — Layer Normalization (2016)](https://arxiv.org/abs/1607.06450) — the LayerNorm paper.
- [Srivastava et al. — Dropout: A Simple Way to Prevent Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) — the Dropout paper.
- [Xiong et al. — On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) — pre-norm vs. post-norm; the analysis behind modern transformers.
- [Distill — Norm matters](https://distill.pub/2019/visualizing-memorization/) — visualisations of how normalisation shapes training dynamics.

---

## Next Chapter

**[Masks](ch-21-mask-cookbook.md)** — express "don't look at padding" and "don't peek at the future" with a single tensor primitive.
