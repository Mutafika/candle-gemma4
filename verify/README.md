# Reference-parity verification

This directory proves that `candle-gemma4` is **numerically reference-correct** — that its
forward graph reproduces [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `gemma4.cpp`, the
implementation it was ported from — not merely "output-stable". It runs the **same GGUF** through
both engines and compares.

Three staged checks, cheap → rigorous:

| Stage | What it proves | Reference tool |
|-------|----------------|----------------|
| **A** greedy token-parity | argmax agrees at every position (catches gross graph bugs) | `llama-completion --temp 0` |
| **B** perplexity parity | the probability distributions agree (no scale/temperature/norm drift) | `llama-perplexity` |
| **C** logit-level diff | per-position top-1 / top-5 / KL / Δlog-prob in the high-mass region | `llama-perplexity --kl-divergence-base` |

## Prerequisites

- llama.cpp on `PATH` (`llama-completion`, `llama-perplexity`). A build that knows Gemma 4 — this
  was validated against build **b9590**.
- The same model both engines load, plus the matching `tokenizer.json` for candle:

```sh
export MODEL=/path/to/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
export TOK=/path/to/tokenizer-gemma4.json
```

- Build the two example binaries (Metal shown; use `--features cuda` or omit for CPU):

```sh
cargo build --release --features metal --example greedy
cargo build --release --features metal --example parity
```

## Stage A — greedy token-parity

```sh
N=64 ./verify/stage_a_greedy.sh
```

Runs both engines greedily (temperature 0, no penalties) on each prompt in `prompts.txt` and
diffs the generated text. Greedy is deterministic, so an exact match for N tokens means argmax
agreed at every step. Tiny quant-kernel rounding can cause *harmless* late divergence; treat
**early** divergence as the real failure. The `greedy` example drives `ModelWeights` directly,
bypassing the chat template + sampling so only the forward graph is under test.

Expected: all prompts `PASS`.

## Stage B + C — perplexity and logit parity

```sh
CTX=128 ./verify/stage_bc_parity.sh
```

1. `llama-perplexity --kl-divergence-base` writes a dump containing llama.cpp's full per-position
   log-prob distributions (quantized to u16) **and the exact token windows it scored**.
2. The `parity` example feeds candle those same windows (via `ModelWeights::forward_all`) and
   compares position-by-position.

Because both perplexities are computed from the same scored positions with one formula, the
recomputed **llama PPL must equal `llama-perplexity`'s printed number** — that equality is itself a
check that the dump was parsed correctly.

### Implementation notes / gotchas

- **BOS per chunk.** llama.cpp's `perplexity()` evaluates independent `n_ctx` windows and replaces
  each window's first token with `<bos>`, but stores the *original* tokens in the dump. Gemma
  degenerates without a leading `<bos>`, so the harness re-applies that substitution
  (`parity.rs`). Without it, the no-BOS chunks score garbage while chunk 0 (which starts with BOS)
  looks fine — a useful tell.
- **Scoring window.** Per `n_ctx` chunk, only positions `[n_ctx/2 .. n_ctx)` are scored (the first
  half is in-window context); count per chunk = `n_ctx − n_ctx/2 − 1`.
- **Tail quantization.** The dump pins the entire low-probability tail to a per-position floor, so
  a *full-vocab* KL or max|Δ| would be dominated by that artifact, not real disagreement. Stage C
  therefore reports KL / Δlog-prob over the **top-64 region**, where the probability mass lives.

## Result (gemma-4-E4B-it-qat-UD-Q4_K_XL, Metal, llama.cpp b9590)

```
Stage A: 5/5 prompts byte-identical at 64 greedy tokens (incl. Japanese + code)

Stage B: candle PPL 4.9797  vs  llama PPL 4.9803   (Δ −0.011%)
Stage C: top-1 agreement 189/189 (100%)   top-5 overlap 5.000/5
         KL(llama‖candle) top-64  mean 1.6e-6  max 1.9e-5 nats
         max |Δ log-prob| top-64  0.0172
```

The residual ~0.017 log-prob / ~1e-6 KL is floating-point + Q4_K quant-kernel rounding between two
independent engines, not a graph discrepancy. Conclusion: **reference-correct.**
