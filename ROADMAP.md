# Roadmap

Where the course is going and how far it has come. A box is ticked when that chapter is merged into `main` with
its tests passing.

## The goal

Build a GPT-style language model from scratch in TypeScript and understand every layer of it. Then use that
understanding to build an **LLM inference engine**, as a separate learning project with its own videos.

## Progress to the GPT

```text
██████████████████░░░░░░░░░  18 of 27 chapters
```

Updated 2026-12-06. Chapters 01 to 17 are done. Chapter 18 is written, restored and merged with the former
Chapter 18a, and waits for its merge into `main`: 479 tests pass, 52 are still to do (they belong to the chapters
ahead), and none fail.

## Done

- [x] **Part 1, the tensor library:** 01 the tensor type, 02 creating tensors, 03 elementwise operations and
  broadcasting, 04 matrix operations, 05 reductions, 06 math primitives
- [x] **Part 2, automatic differentiation:** 07 calculus for machine learning, 08a autograd forward, 08b autograd
  backward, 09 gradient descent, 10 the tensor autograd bridge
- [x] **Part 3, neural-network building blocks:** 11 activation functions, 12 loss functions, 13 the linear layer,
  14 optimizers, 15 the training loop
- [x] **Part 4, text:** 16 the character tokenizer, 17 the BPE tokenizer

## Next: the route to a decoder-only GPT

Proposed on 2026-11-27, after an outside review of the code and the docs. The GPT, and modern models like Llama and
Qwen, use the decoder only, so the encoder-decoder chapters (below) become optional.

- [ ] **18 token embeddings** — **written, waiting for its merge** on `starter/ch-18-embeddings`.
  - Written in September 2026 on a local branch of a separate clone (`C:/Users/abhis/source/repo/neural-nets`) that
    was never pushed, so `main` never saw it; restored on 2026-12-06.
  - The former Chapter 18a (merged as PR #18) is now part of it: `TensorValue.gather` is the embedding's lookup, and
    `TensorValue.matMul` over leading axes lets the next layer read `[batch, seq, dModel]`. Its six elementwise
    operations (`sub`, `div`, `exp`, `log`, `sqrt`, `pow`) are implemented and are taught in Chapter 20, where
    LayerNorm first needs them.
  - [x] `Embedding` through `gather`; scatter-add backward; ids checked
  - [x] `TensorValue.matMul` for any number of leading axes; `Linear` on `[..., inputDim]` with no edit
  - [x] three new figures for the matmul part
  - [ ] Chapter 16 restyled to the Chapter 17/18 format (numbered sections → discovery-led headings)
- [ ] 19 positional encoding
- [ ] 20 LayerNorm and dropout (its doc already holds the six-operations section; the rest is the old draft)
- [ ] 21 masks
- [ ] 22 self-attention
- [ ] 23 multi-head attention
- [ ] 25 the feed-forward block
- [ ] 30 the decoder-only GPT (with Chapter 28's parts a GPT needs: shifted targets, loss masking, perplexity, the
  overfit-one-batch test)

## Then: the pieces modern models use

- [ ] RMSNorm
- [ ] RoPE, rotary position embeddings
- [ ] SwiGLU
- [ ] grouped-query attention
- [ ] the KV cache, and sampling

## After the course: the inference engine

- [ ] An LLM inference engine, built for learning, as its own project with its own videos

## Optional: the encoder-decoder transformer

The 2017 design for translation. Worth a visit later; not on the way to the GPT.

- [ ] 24 cross-attention
- [ ] 26 the encoder block
- [ ] 27 the decoder block
- [ ] 28 sequence data and training objectives (its sequence-to-sequence parts)
- [ ] 29 the full transformer

## Before Chapter 18

- [ ] **Tooling:** `tsc` reports 141 errors that Bun ignores: imports ending in `.ts` need
  `allowImportingTsExtensions` and `noEmit` in `tsconfig.json`; `bun install` brings the `bun:test` types; and
  `src/index.ts` exports `relu`, `sigmoid` and `softmax` twice (once from `tensor`, once from `nn`).
- [ ] **Each remaining chapter's doc is rewritten just before it is started:** in Chapter 13's style, using only the
  real API in `src/`, with a small worked example after every formula and no implementation code. Then a separate
  pass checks every number and every function call against `src/`.
- [ ] **Known corrections** for those rewrites:
  - Chapter 22's √d_k: a dot product of random vectors has mean 0; what grows is its spread, like √d_k (its own
    "about 8× for d_k = 64" is √64).
  - Masks use −1e9, as `src/tokenizer/masks.ts` does, never −Infinity: a fully masked row then stays finite
    instead of turning into NaN.
  - Chapter 22 hands over `causalMask`'s code; the reader writes it.
  - Chapters 18 to 30 use the old scalar `Value` API and methods that don't exist (`.mulScalar`, `.softmax` on a
    tensor value); they should use `TensorValue`.
