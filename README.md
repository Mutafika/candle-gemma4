# candle-gemma4

Quantized **Gemma 4** (E-series, dense — E2B / E4B) GGUF inference for
[candle](https://github.com/huggingface/candle), built for **Metal** (Apple GPU) and
designed so the Per-Layer-Embeddings (PLE) table doesn't blow up memory.

## Why

candle-transformers ships `quantized_gemma3` but **no quantized Gemma 4**, and Gemma 4's
PLE table (`per_layer_token_embd`, e.g. `262144 × 10752` on E4B) is exactly what makes
naive quantized ports run out of RAM — dequantizing it to F32 costs ~11 GB, and on the
Metal backend the intermediate buffer is retained in the pool, so it's worse there.

This crate fixes that:

- **PLE stays quantized (Q4_0, ~1.6 GB)** on the CPU; each forward dequantizes only the
  handful of rows it actually looks up (`PleEmbd::gather`) — no giant tensor ever exists.
- **RoPE tables are shared** across the 42 layers (there are only two configs,
  sliding/global) instead of rebuilt per layer.

Net on Gemma 4 **E4B** (Metal): peak **~33 GB → ~12 GB**, output bit-identical.

## Usage

```rust
use candle_gemma4::Gemma4;

let g = Gemma4::load(
    "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
    "tokenizer.json",
)?;                                  // Metal if built with --features metal, else CPU
let reply = g.chat("", "自己紹介して。")?;
println!("{reply}");
# Ok::<(), String>(())
```

Streaming + warmup:

```rust
g.warmup()?;                         // JIT-compile Metal kernels up front
g.chat_stream("", "…", |full| {       // called with the full clean text each token
    // repaint UI with `full`
})?;
```

Build with `--features metal` (Apple) or `--features cuda` (NVIDIA); default is CPU.

```sh
cargo run --release --features metal --example chat -- model.gguf tokenizer.json "こんにちは"
```

## Status / caveats

- Output-stable and memory-optimized on Metal.
- **Numerically verified reference-correct against llama.cpp** (`gemma4.cpp`) on the same
  GGUF — see [`verify/`](verify/). On Gemma 4 E4B (Q4_K_XL, Metal, llama.cpp b9590):
  greedy output is byte-identical for 64 tokens across English/Japanese/code prompts;
  perplexity matches to **−0.011%** (4.9797 vs 4.9803); top-1 agreement is **100%** and
  KL over the top-64 region is **~1e-6 nats**. The residual is Q4_K quant-kernel rounding,
  not a graph difference. Run it yourself with `verify/stage_a_greedy.sh` and
  `verify/stage_bc_parity.sh`.
- E4B (dense) only; the 26B-A4B MoE path is not implemented.

PRs and validation welcome.

## Attribution / license

MIT (see `LICENSE`). The transformer in `src/quantized_gemma4.rs` is **derived from
candle's `candle-transformers/src/models/quantized_gemma3.rs`** (© Hugging Face,
dual MIT / Apache-2.0); the Gemma 4 graph follows
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `src/models/gemma4.cpp`.
