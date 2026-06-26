//! Minimal one-shot runner.
//!
//!   cargo run --release --features metal --example chat -- \
//!       /path/to/gemma-4-E4B-it-Q4_K.gguf /path/to/tokenizer.json "自己紹介して。"
//!
//! The third arg (prompt) is optional.

use candle_gemma4::Gemma4;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: chat <gguf> <tokenizer.json> [prompt]";
    let gguf = args.get(1).ok_or(usage)?;
    let tokenizer = args.get(2).ok_or(usage)?;
    let prompt = args.get(3).map(String::as_str).unwrap_or("自己紹介して。");

    eprintln!("loading {gguf} …");
    let g = Gemma4::load(gguf, tokenizer)?;
    let out = g.chat("", prompt)?;
    println!("{out}");
    Ok(())
}
