//! Quantized **Gemma 4** (E-series, dense — e.g. E2B / E4B) GGUF inference for
//! [candle](https://github.com/huggingface/candle), with a focus on **Metal** and a
//! memory-frugal Per-Layer-Embeddings (PLE) implementation.
//!
//! candle-transformers ships `quantized_gemma3` but **no** quantized Gemma 4, and the
//! Gemma 4 PLE table is what makes naive quantized ports blow up RAM. This crate keeps
//! that table quantized (Q4_0) and dequantizes only the gathered rows on the fly, and
//! shares the RoPE tables across layers — taking E4B from ~33 GB peak down to ~12 GB
//! (see `quantized_gemma4.rs`). The transformer (`quantized_gemma4.rs`) is derived from
//! candle's `quantized_gemma3.rs` (© HuggingFace, MIT/Apache-2.0); the Gemma 4 graph
//! (PLE, attention scale, GQA, sliding-window pattern) follows llama.cpp's `gemma4.cpp`.
//!
//! ```no_run
//! use candle_gemma4::Gemma4;
//! let g = Gemma4::load("gemma-4-E4B-it-Q4_K.gguf", "tokenizer.json")?;
//! let out = g.chat("", "自己紹介して。")?;
//! println!("{out}");
//! # Ok::<(), String>(())
//! ```
//!
//! Status: output-stable, memory-optimized on Metal, and numerically verified
//! reference-correct against llama.cpp on the same GGUF (greedy byte-identical;
//! perplexity within 0.011%; top-1 agreement 100%) — see `verify/`.

mod quantized_gemma4;
pub use quantized_gemma4::{MAX_SEQ_LEN, ModelWeights};

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::utils::apply_repeat_penalty;
use tokenizers::Tokenizer;

const MAX_NEW_TOKENS: usize = 512;
// Gemma4-it 推奨に寄せつつ、暴走を抑えるためやや低温。
const TEMPERATURE: f64 = 0.7;
const TOP_P: f64 = 0.9;
const TOP_K: usize = 64;
const REPEAT_PENALTY: f32 = 1.05;
const REPEAT_LAST_N: usize = 64;
const SEED_BASE: u64 = 299792458;

/// A loaded Gemma 4 model, ready for chat-style generation. Construct once (it owns the
/// weights + tokenizer) and reuse — `chat`/`chat_stream` are single-flight (an internal
/// `Mutex` serialises access to the model state). Each call prefills at `index_pos=0`,
/// discarding the previous turn's KV cache, so calls are independent.
pub struct Gemma4 {
    model: Mutex<ModelWeights>,
    tokenizer: Tokenizer,
    device: Device,
    bos_id: u32,
    stop_ids: Vec<u32>,
    call_seq: AtomicU64,
}

/// Metal when built with `--features metal`, otherwise CPU.
pub fn default_device() -> Result<Device, String> {
    #[cfg(feature = "metal")]
    {
        Device::new_metal(0).map_err(|e| format!("metal device 初期化失敗: {e}"))
    }
    #[cfg(not(feature = "metal"))]
    {
        Ok(Device::Cpu)
    }
}

impl Gemma4 {
    /// Load a GGUF + `tokenizer.json` on the [`default_device`].
    pub fn load(gguf_path: &str, tokenizer_path: &str) -> Result<Self, String> {
        Self::load_on(gguf_path, tokenizer_path, default_device()?)
    }

    /// Load on an explicit device.
    pub fn load_on(gguf_path: &str, tokenizer_path: &str, device: Device) -> Result<Self, String> {
        let mut file = std::fs::File::open(gguf_path)
            .map_err(|e| format!("GGUF open 失敗 ({gguf_path}): {e}"))?;
        let content =
            gguf_file::Content::read(&mut file).map_err(|e| format!("GGUF read 失敗: {e}"))?;
        let model = ModelWeights::from_gguf(content, &mut file, &device)
            .map_err(|e| format!("model 構築失敗: {e}"))?;

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| format!("tokenizer load 失敗 ({tokenizer_path}): {e}"))?;

        let bos_id = model.bos_id;
        let mut stop_ids = vec![model.eos_id];
        if let Some(eot) = model.eot_id {
            if !stop_ids.contains(&eot) {
                stop_ids.push(eot);
            }
        }

        Ok(Self {
            model: Mutex::new(model),
            tokenizer,
            device,
            bos_id,
            stop_ids,
            call_seq: AtomicU64::new(0),
        })
    }

    /// Run the model + JIT-compile Metal kernels by forwarding one token and discarding it.
    /// Call from a background thread at startup to hide the first-chat cold start.
    pub fn warmup(&self) -> Result<(), String> {
        let mut model = self.model.lock().map_err(|_| "model mutex poisoned".to_string())?;
        let input = Tensor::new(&[self.bos_id], &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("warmup tensor 失敗: {e}"))?;
        model
            .forward(&input, 0)
            .map_err(|e| format!("warmup forward 失敗: {e}"))?;
        Ok(())
    }

    /// `system` + `user` for one turn (non-streaming): folds `chat_stream` to the final string.
    pub fn chat(&self, system: &str, user: &str) -> Result<String, String> {
        let mut acc = String::new();
        self.chat_stream(system, user, |full| acc = full.to_string())?;
        finalize(&acc)
    }

    /// Streaming: `on_update` is called with the **full accumulated clean text** each time a
    /// token decodes (not a delta — robust to byte-level BPE re-segmentation; the caller just
    /// replaces). Synchronous/blocking; call from a worker thread in a GUI.
    pub fn chat_stream(
        &self,
        system: &str,
        user: &str,
        mut on_update: impl FnMut(&str),
    ) -> Result<(), String> {
        // Gemma は system role を持たないので system は user turn の先頭に畳む。
        let merged = if system.trim().is_empty() {
            user.to_string()
        } else {
            format!("{system}\n\n{user}")
        };
        let prompt = format!("<start_of_turn>user\n{merged}<end_of_turn>\n<start_of_turn>model\n");

        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("encode 失敗: {e}"))?;
        let mut prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();
        // <bos> 必須 (tokenizer.json は前置しない)。これが無いと degenerate 反復になる。
        if prompt_tokens.first() != Some(&self.bos_id) {
            prompt_tokens.insert(0, self.bos_id);
        }
        if prompt_tokens.is_empty() {
            return Err("prompt が空 token になった".to_string());
        }

        let mut model = self.model.lock().map_err(|_| "model mutex poisoned".to_string())?;

        let sampling = if TEMPERATURE <= 0.0 {
            Sampling::ArgMax
        } else {
            Sampling::TopKThenTopP { k: TOP_K, p: TOP_P, temperature: TEMPERATURE }
        };
        let seed = SEED_BASE ^ self.call_seq.fetch_add(1, Ordering::Relaxed);
        let mut logits_processor = LogitsProcessor::from_sampling(seed, sampling);

        // prefill: index_pos=0 が前 turn の KV cache を破棄 (reset 相当)。
        let input = Tensor::new(prompt_tokens.as_slice(), &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("input tensor 失敗: {e}"))?;
        let logits = model
            .forward(&input, 0)
            .and_then(|l| l.squeeze(0))
            .map_err(|e| format!("prefill forward 失敗: {e}"))?;
        let mut next = logits_processor
            .sample(&logits)
            .map_err(|e| format!("sample 失敗: {e}"))?;

        let mut out: Vec<u32> = Vec::with_capacity(MAX_NEW_TOKENS);
        let mut emitted = String::new();

        // out を全 decode → control token 残骸を除去 → 前回と変われば全文を on_update。
        let flush = |out: &[u32],
                     emitted: &mut String,
                     on_update: &mut dyn FnMut(&str)|
         -> Result<(), String> {
            let full = self
                .tokenizer
                .decode(out, true)
                .map_err(|e| format!("decode 失敗: {e}"))?;
            let clean = full.replace("<end_of_turn>", "").replace("<start_of_turn>", "");
            if clean != *emitted {
                on_update(&clean);
                *emitted = clean;
            }
            Ok(())
        };

        if !self.stop_ids.contains(&next) {
            out.push(next);
            flush(&out, &mut emitted, &mut on_update)?;
        }

        for step in 0..MAX_NEW_TOKENS {
            if self.stop_ids.contains(&next) {
                break;
            }
            let input = Tensor::new(&[next], &self.device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("step tensor 失敗: {e}"))?;
            let logits = model
                .forward(&input, prompt_tokens.len() + step)
                .and_then(|l| l.squeeze(0))
                .map_err(|e| format!("decode forward 失敗: {e}"))?;
            let logits = if REPEAT_PENALTY == 1.0 {
                logits
            } else {
                let start = out.len().saturating_sub(REPEAT_LAST_N);
                apply_repeat_penalty(&logits, REPEAT_PENALTY, &out[start..])
                    .map_err(|e| format!("repeat penalty 失敗: {e}"))?
            };
            next = logits_processor
                .sample(&logits)
                .map_err(|e| format!("sample 失敗: {e}"))?;
            if self.stop_ids.contains(&next) {
                break;
            }
            out.push(next);
            flush(&out, &mut emitted, &mut on_update)?;
        }

        if emitted.trim().is_empty() {
            return Err("SLM が空応答を返しました (もう一度送信してください)".to_string());
        }
        Ok(())
    }
}

/// trim + 空応答を弾く共通後処理。
fn finalize(raw: &str) -> Result<String, String> {
    let content = raw.trim().to_string();
    if content.is_empty() {
        return Err("SLM が空応答を返しました (もう一度送信してください)".to_string());
    }
    Ok(content)
}
