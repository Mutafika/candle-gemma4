//! **Stage A — greedy (argmax) generation for reference-parity checks.**
//!
//! Pure argmax: no temperature, no top-k / top-p, no repeat penalty. The output is therefore
//! a deterministic function of (weights, tokenizer, prompt) alone, which makes it directly
//! comparable to llama.cpp run in greedy mode (`--temp 0`). This bypasses the [`Gemma4`]
//! wrapper (which applies a chat template + stochastic sampling) and drives `ModelWeights`
//! directly so nothing but the forward graph is under test.
//!
//! By default the prompt is fed as **raw text continuation** (BOS + prompt, no chat template)
//! so it lines up with `llama-cli -no-cnv`. Pass `--chat` to wrap it in Gemma's
//! `<start_of_turn>` template instead.
//!
//! ```sh
//! cargo run --release --features metal --example greedy -- \
//!     model.gguf tokenizer.json "The quick brown fox" 48
//!
//! # reference:
//! llama-cli -m model.gguf -p "The quick brown fox" -n 48 --temp 0 -no-cnv --no-display-prompt
//! ```
//!
//! Prints the prompt token ids, the generated token ids, and the decoded continuation, so a
//! driver script can diff token streams across the two engines.

use candle_core::quantized::gguf_file;
use candle_core::{D, Tensor};
use candle_gemma4::{ModelWeights, default_device};
use tokenizers::Tokenizer;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: greedy <gguf> <tokenizer.json> <prompt> [n_tokens=48] [--chat]";
    let gguf = args.get(1).ok_or(usage)?;
    let tokenizer_path = args.get(2).ok_or(usage)?;
    let prompt = args.get(3).ok_or(usage)?;
    let n_tokens: usize = args
        .get(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(48);
    let chat = args.iter().any(|a| a == "--chat");

    let device = default_device()?;

    eprintln!("loading {gguf} on {device:?} …");
    let mut file = std::fs::File::open(gguf).map_err(|e| format!("GGUF open ({gguf}): {e}"))?;
    let content = gguf_file::Content::read(&mut file).map_err(|e| format!("GGUF read: {e}"))?;
    let mut model =
        ModelWeights::from_gguf(content, &mut file, &device).map_err(|e| format!("model: {e}"))?;
    let tokenizer =
        Tokenizer::from_file(tokenizer_path).map_err(|e| format!("tokenizer ({tokenizer_path}): {e}"))?;

    // Build prompt tokens. Raw continuation by default; chat template under --chat.
    let text = if chat {
        format!("<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n")
    } else {
        prompt.clone()
    };
    let encoding = tokenizer.encode(text, true).map_err(|e| format!("encode: {e}"))?;
    let mut prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();
    // Gemma needs an explicit <bos>; tokenizer.json does not prepend it.
    if prompt_tokens.first() != Some(&model.bos_id) {
        prompt_tokens.insert(0, model.bos_id);
    }

    let mut stop_ids = vec![model.eos_id];
    if let Some(eot) = model.eot_id {
        stop_ids.push(eot);
    }

    println!("# prompt_tokens ({}): {:?}", prompt_tokens.len(), prompt_tokens);

    // prefill at index_pos = 0 (resets KV cache), then incremental greedy decode.
    let input = Tensor::new(prompt_tokens.as_slice(), &device)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| format!("input tensor: {e}"))?;
    let logits = model.forward(&input, 0).map_err(|e| format!("prefill: {e}"))?;
    let mut next = argmax(&logits)?;

    let mut generated: Vec<u32> = Vec::with_capacity(n_tokens);
    for step in 0..n_tokens {
        if stop_ids.contains(&next) {
            break;
        }
        generated.push(next);
        let input = Tensor::new(&[next], &device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("step tensor: {e}"))?;
        let logits = model
            .forward(&input, prompt_tokens.len() + step)
            .map_err(|e| format!("decode: {e}"))?;
        next = argmax(&logits)?;
    }

    let decoded = tokenizer
        .decode(&generated, true)
        .map_err(|e| format!("decode: {e}"))?;

    println!("# generated_tokens ({}): {:?}", generated.len(), generated);
    println!("# text:");
    println!("{decoded}");
    Ok(())
}

/// argmax over the last dim of a `[1, vocab]` (or `[vocab]`) logits tensor.
fn argmax(logits: &Tensor) -> Result<u32, String> {
    let logits = if logits.rank() == 2 {
        logits.squeeze(0).map_err(|e| format!("squeeze: {e}"))?
    } else {
        logits.clone()
    };
    let idx = logits
        .argmax(D::Minus1)
        .and_then(|t| t.to_scalar::<u32>())
        .map_err(|e| format!("argmax: {e}"))?;
    Ok(idx)
}
