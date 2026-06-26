//! **Stage B + C — perplexity and logit-level parity against llama.cpp.**
//!
//! Both stages share one source of truth: a llama.cpp "kl-divergence base" dump, which stores
//! llama.cpp's full per-position log-probability distribution (quantized to u16) plus the exact
//! token windows it evaluated. Generate it with:
//!
//! ```sh
//! llama-perplexity -m model.gguf -f verify/corpus.txt -c 128 -ngl 99 --no-warmup \
//!     --kl-divergence-base llama.kld
//! ```
//!
//! This example then runs candle over the *same* token windows (via `forward_all`) and, position
//! by position, compares the two engines' distributions on identical inputs. Because both PPLs
//! and the KL are computed from the same scored positions with one formula, there is no
//! methodology mismatch — the recomputed llama PPL must equal llama-perplexity's printed number,
//! which doubles as a check that the dump was parsed correctly.
//!
//! ```sh
//! cargo run --release --features metal --example parity -- llama.kld model.gguf
//! ```
//!
//! Metrics reported:
//!   - Stage B: candle PPL vs llama PPL over identical scored positions.
//!   - Stage C: top-1 agreement, top-5 overlap, mean/max KL(llama‖candle), max |Δ log-prob|.

use candle_core::quantized::gguf_file;
use candle_core::{IndexOp, Tensor};
use candle_gemma4::{ModelWeights, default_device};

/// Parsed llama.cpp kl-divergence base dump (`_logits_` format).
struct Kld {
    raw: Vec<u8>,
    n_ctx: usize,
    n_vocab: usize,
    n_chunk: usize,
    tokens: Vec<u32>,
    blocks_off: usize,
    block_bytes: usize,
    scored: usize, // scored positions per chunk = n_ctx - n_ctx/2 - 1
    first: usize,  // = n_ctx/2
}

impl Kld {
    fn load(path: &str) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        if &raw[..8] != b"_logits_" {
            return Err(format!("bad magic: {:?}", &raw[..8]));
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let n_ctx = rd_u32(8) as usize;
        let n_vocab = i32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let n_chunk = i32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let tokens_off = 20;
        let tokens: Vec<u32> = (0..n_chunk * n_ctx)
            .map(|i| {
                let o = tokens_off + i * 4;
                i32::from_le_bytes(raw[o..o + 4].try_into().unwrap()) as u32
            })
            .collect();
        let blocks_off = tokens_off + n_chunk * n_ctx * 4;
        // nv u16 per stored position: [scale:f32][min_lp:f32] = 4 u16, then n_vocab u16.
        let nv = 2 * ((n_vocab + 1) / 2) + 4;
        let block_bytes = nv * 2;
        let first = n_ctx / 2;
        let scored = n_ctx - first - 1;
        Ok(Self {
            raw,
            n_ctx,
            n_vocab,
            n_chunk,
            tokens,
            blocks_off,
            block_bytes,
            scored,
            first,
        })
    }

    /// Dequantize llama.cpp's log-prob distribution for scored index `k` of chunk `c`.
    /// `logprob[i] = min_lp + scale * q[i]`.
    fn logprobs(&self, c: usize, k: usize) -> Vec<f32> {
        let base = self.blocks_off + (c * self.scored + k) * self.block_bytes;
        let scale = f32::from_le_bytes(self.raw[base..base + 4].try_into().unwrap());
        let min_lp = f32::from_le_bytes(self.raw[base + 4..base + 8].try_into().unwrap());
        let q0 = base + 8;
        (0..self.n_vocab)
            .map(|i| {
                let o = q0 + i * 2;
                let q = u16::from_le_bytes(self.raw[o..o + 2].try_into().unwrap());
                min_lp + scale * q as f32
            })
            .collect()
    }
}

/// Numerically-stable log_softmax of a logits row.
fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&x| ((x - m) as f64).exp()).sum();
    let lse = m as f64 + sum.ln();
    logits.iter().map(|&x| (x as f64 - lse) as f32).collect()
}

fn argmax(xs: &[f32]) -> usize {
    let mut bi = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi
}

/// Indices of the top-k values (descending).
fn topk(xs: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    idx.select_nth_unstable_by(k.min(xs.len()) - 1, |&a, &b| {
        xs[b].partial_cmp(&xs[a]).unwrap()
    });
    idx.truncate(k);
    idx
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: parity <llama.kld> <gguf>";
    let kld_path = args.get(1).ok_or(usage)?;
    let gguf = args.get(2).ok_or(usage)?;

    let kld = Kld::load(kld_path)?;
    eprintln!(
        "kld: n_ctx={} n_vocab={} n_chunk={} scored/chunk={}",
        kld.n_ctx, kld.n_vocab, kld.n_chunk, kld.scored
    );

    let device = default_device()?;
    eprintln!("loading {gguf} on {device:?} …");
    let mut file = std::fs::File::open(gguf).map_err(|e| format!("open {gguf}: {e}"))?;
    let content = gguf_file::Content::read(&mut file).map_err(|e| format!("gguf: {e}"))?;
    let mut model =
        ModelWeights::from_gguf(content, &mut file, &device).map_err(|e| format!("model: {e}"))?;

    // accumulators
    let mut nll_candle = 0f64;
    let mut nll_llama = 0f64;
    let mut n = 0usize;
    let mut top1_agree = 0usize; // candle top-1 == llama top-1
    let mut top1_candle_actual = 0usize; // candle top-1 == gold next token
    let mut top1_llama_actual = 0usize;
    let mut top5_overlap = 0usize; // summed |candle_top5 ∩ llama_top5|
    let mut kl_sum = 0f64;
    let mut kl_max = 0f64;
    let mut absdiff_max = 0f32;

    for c in 0..kld.n_chunk {
        let mut chunk: Vec<u32> = kld.tokens[c * kld.n_ctx..(c + 1) * kld.n_ctx].to_vec();
        // llama.cpp's perplexity replaces each chunk's first token with BOS during evaluation
        // (but stores the original tokens in the dump). Gemma requires BOS, so replicate it.
        chunk[0] = model.bos_id;
        let input = Tensor::new(chunk.as_slice(), &device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("input: {e}"))?;
        // candle logits for the scored positions only: [scored, vocab].
        let logits = model
            .forward_all(&input, 0)
            .and_then(|l| l.i(0))
            .and_then(|l| l.narrow(0, kld.first, kld.scored))
            .map_err(|e| format!("forward_all: {e}"))?;
        let logits: Vec<Vec<f32>> = logits.to_vec2::<f32>().map_err(|e| format!("to_vec2: {e}"))?;

        let mut chunk_nll_candle = 0f64;
        let mut chunk_nll_llama = 0f64;
        for k in 0..kld.scored {
            let j = kld.first + k; // logits at position j predict token j+1
            let actual = chunk[j + 1] as usize;

            let clp = log_softmax(&logits[k]);
            let llp = kld.logprobs(c, k);

            nll_candle += -clp[actual] as f64;
            nll_llama += -llp[actual] as f64;
            chunk_nll_candle += -clp[actual] as f64;
            chunk_nll_llama += -llp[actual] as f64;
            n += 1;

            let ct1 = argmax(&clp);
            let lt1 = argmax(&llp);
            if ct1 == lt1 {
                top1_agree += 1;
            }
            if ct1 == actual {
                top1_candle_actual += 1;
            }
            if lt1 == actual {
                top1_llama_actual += 1;
            }

            let c5 = topk(&clp, 5);
            let l5 = topk(&llp, 5);
            top5_overlap += c5.iter().filter(|i| l5.contains(i)).count();

            // Fine-grained divergence over the top-K *region* only. The kld dump quantizes the
            // whole low-probability tail to a per-position floor (min_lp), so a full-vocab KL or
            // max|Δ| would be dominated by that quantization artifact, not by real disagreement.
            // The probability mass lives in the top tokens; compare there, renormalized.
            const K: usize = 64;
            let mut union: Vec<usize> = topk(&clp, K);
            for &i in topk(&llp, K).iter() {
                if !union.contains(&i) {
                    union.push(i);
                }
            }
            let lse = |lps: &[f32]| -> f64 {
                let m = union.iter().map(|&i| lps[i]).fold(f32::NEG_INFINITY, f32::max);
                m as f64 + union.iter().map(|&i| ((lps[i] - m) as f64).exp()).sum::<f64>().ln()
            };
            let (lse_l, lse_c) = (lse(&llp), lse(&clp));
            let mut kl = 0f64;
            let mut amax = 0f32;
            for &i in &union {
                let pl = (llp[i] as f64 - lse_l).exp();
                kl += pl * ((llp[i] as f64 - lse_l) - (clp[i] as f64 - lse_c));
                let ad = (llp[i] - clp[i]).abs();
                if ad > amax {
                    amax = ad;
                }
            }
            kl_sum += kl;
            if kl > kl_max {
                kl_max = kl;
            }
            if amax > absdiff_max {
                absdiff_max = amax;
            }
        }
        eprintln!(
            "  chunk {}/{} done — candle PPL {:.3}  llama PPL {:.3}  (start tok {})",
            c + 1,
            kld.n_chunk,
            (chunk_nll_candle / kld.scored as f64).exp(),
            (chunk_nll_llama / kld.scored as f64).exp(),
            chunk[0],
        );
    }

    let ppl_candle = (nll_candle / n as f64).exp();
    let ppl_llama = (nll_llama / n as f64).exp();

    println!("\n================ parity over {n} scored positions ================");
    println!("Stage B — perplexity (identical positions, one formula):");
    println!("  candle PPL = {ppl_candle:.4}");
    println!("  llama  PPL = {ppl_llama:.4}   (must equal llama-perplexity's printed number)");
    println!(
        "  Δ          = {:+.4}  ({:+.3}%)",
        ppl_candle - ppl_llama,
        100.0 * (ppl_candle - ppl_llama) / ppl_llama
    );
    println!("\nStage C — distribution agreement:");
    println!(
        "  top-1 agreement (candle vs llama) = {}/{}  ({:.2}%)",
        top1_agree,
        n,
        100.0 * top1_agree as f64 / n as f64
    );
    println!(
        "  top-5 overlap (mean of 5)         = {:.3}/5",
        top5_overlap as f64 / n as f64
    );
    println!(
        "  next-token top-1 accuracy         = candle {:.2}% / llama {:.2}%",
        100.0 * top1_candle_actual as f64 / n as f64,
        100.0 * top1_llama_actual as f64 / n as f64
    );
    println!(
        "  KL(llama‖candle) over top-64 region  mean = {:.3e} nats   max = {:.3e} nats",
        kl_sum / n as f64,
        kl_max
    );
    println!("  max |Δ log-prob| over top-64 region = {absdiff_max:.4}");
    Ok(())
}
