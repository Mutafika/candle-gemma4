//! Gemma 4 (E-series, dense) quantized inference for kuse (niente から移植・自作)。
//!
//! candle 本家には quantized_gemma4 が無いので自作する。土台は candle 0.10 の
//! `quantized_gemma3.rs` (attention / mask / RoPE / GQA はほぼ同型)、PLE と各種定数は
//! llama.cpp の `src/models/gemma4.cpp` graph を一次ソースに移植した。
//!
//! gemma3 との差分 (llama.cpp gemma4.cpp 由来、要 diff 検証):
//!   - attention scale = **1.0** (head_dim での割り算なし。scaling は QAT で q_norm に畳まれている)
//!   - FFN / PLE gate の活性化は **GELU (tanh 近似)**。gemma3 template の SiLU ではない
//!   - V も **重み無し RMSNorm** を通す (`ggml_rms_norm(Vcur, eps)`)
//!   - PLE (per-layer embeddings): per_layer_token_embd を lookup → model_proj 投影 (×1/√n_embd)
//!     → proj_norm → (token_embd ×√n_embd_per_layer) と加算 → ×1/√2。各 block で
//!     inp_gate→GELU→×per-layer slice→proj→post_norm→残差、最後に layer_output_scale
//!   - 一部 layer は KV を持たず (E4B: layer 0-23 のみ自前 KV、24-41 は共有)、
//!     同じ SWA 型の直近自前 KV layer の K/V を借りて attend する
//!
//! E4B は dense なので 26B-A4B の MoE 経路は未実装 (将来 picker 用に別途)。

use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{Embedding, Module};
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::repeat_kv;

pub const MAX_SEQ_LEN: usize = 131072;

const DEFAULT_SLIDING_WINDOW_PATTERN: usize = 6; // 5 sliding : 1 global
const DEFAULT_ROPE_FREQ_BASE: f32 = 1_000_000.;
const DEFAULT_ROPE_FREQ_BASE_SWA: f32 = 10_000.;

/// llama.cpp gemma4.cpp: `hparams.f_attention_scale = 1.0f` (no pre-attn scaling).
const ATTENTION_SCALE: f64 = 1.0;

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    /// `freq_factors` (llama.cpp の rope_freqs, len = head_dim/2) があれば inv_freq を割る。
    /// global layer のみ持つ。E4B では実測ほぼ 1.0 だが一般化のため対応。
    fn new(
        head_dim: usize,
        rope_frequency: f32,
        freq_factors: Option<&[f32]>,
        device: &Device,
    ) -> Result<Self> {
        let theta: Vec<f32> = (0..head_dim)
            .step_by(2)
            .enumerate()
            .map(|(idx, i)| {
                let inv = 1f32 / rope_frequency.powf(i as f32 / head_dim as f32);
                match freq_factors {
                    Some(ff) if idx < ff.len() && ff[idx] != 0.0 => inv / ff[idx],
                    _ => inv,
                }
            })
            .collect();
        let theta = Tensor::new(theta.as_slice(), device)?;
        let idx_theta = Tensor::arange(0, MAX_SEQ_LEN as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((MAX_SEQ_LEN, 1))?
            .matmul(&theta.reshape((1, theta.elem_count()))?)?;
        Ok(Self {
            cos: idx_theta.cos()?,
            sin: idx_theta.sin()?,
        })
    }

    fn apply(&self, q: &Tensor, index_pos: usize, seq_len: usize) -> Result<Tensor> {
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // gemma4: GELU (tanh 近似), parallel gate*up
        let gate = self.gate.forward(xs)?.gelu()?;
        let up = self.up.forward(xs)?;
        self.down.forward(&(gate * up)?)
    }
}

#[derive(Debug, Clone)]
struct PerLayer {
    inp_gate: QMatMul,  // [n_embd -> n_embd_per_layer]
    proj: QMatMul,      // [n_embd_per_layer -> n_embd]
    post_norm: RmsNorm, // over n_embd
}

#[derive(Debug, Clone)]
struct Layer {
    attn_norm: RmsNorm,
    wq: QMatMul,
    wo: QMatMul,
    attn_q_norm: RmsNorm,
    // 自前 KV を持つ layer のみ (E4B: 0..24)。共有 layer は kv_source から借りる。
    wk: Option<QMatMul>,
    wv: Option<QMatMul>,
    attn_k_norm: Option<RmsNorm>,
    attn_post_norm: RmsNorm,

    mlp: Mlp,
    ffn_norm: RmsNorm,
    ffn_post_norm: RmsNorm,

    per_layer: PerLayer,
    out_scale: Option<Tensor>, // scalar [1]

    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rms_eps: f64,
    rotary: RotaryEmbedding,
    sliding_window: Option<usize>,
    /// この layer が attend する K/V の出所 layer index (自前なら自分自身)。
    kv_source: usize,
    /// forward 跨ぎで保持する KV cache (自前 KV layer のみ非 None)。index_pos==0 で reset。
    kv_cache: Option<(Tensor, Tensor)>,
}

/// PLE token embedding (per_layer_token_embd) を **Q4_0 のまま CPU に保持**し、forward で
/// 必要な token 行だけ on-the-fly に展開する row-gather lookup。
///
/// この table は [n_vocab=262144, npl*n_layer=10752]。F32 全展開すると 11.27GB 常駐し、
/// メモリ枯渇で OS ごと落とす最大要因だった (F16 全展開でも dequantize の F32 中間が
/// 残って改善しない)。実際に使うのは 1 回の forward で gather する数百行だけなので、
/// 量子化バイト列 (~1.58GB) のまま持ち、該当行 (各 10752 値 = 336 ブロック) だけ
/// Q4_0 → F32 展開して device へ送る。これで巨大な中間テンソルを一切作らない。
#[derive(Debug, Clone)]
struct PleEmbd {
    /// Q4_0 raw bytes, row-major [n_vocab, cols]。row = cols/32 ブロック連続。
    data: Vec<u8>,
    /// 1 行の要素数 (= npl * n_layer)。32 の倍数前提 (Q4_0 ブロック境界)。
    cols: usize,
}

impl PleEmbd {
    const QK: usize = 32; // Q4_0 のブロック要素数
    const BLK_BYTES: usize = 2 + Self::QK / 2; // f16 scale(2) + 4bit×32 packed(16) = 18

    fn from_qtensor(qt: &QTensor) -> Result<Self> {
        if qt.dtype() != GgmlDType::Q4_0 {
            candle_core::bail!(
                "per_layer_token_embd は Q4_0 前提だが {:?} だった (row-gather 未対応)",
                qt.dtype()
            );
        }
        let dims = qt.shape().dims().to_vec();
        let cols = *dims.last().expect("PLE table は 2 次元");
        if cols % Self::QK != 0 {
            candle_core::bail!("PLE cols={cols} が {} の倍数でない", Self::QK);
        }
        Ok(Self {
            data: qt.data()?.into_owned(),
            cols,
        })
    }

    /// `tokens` の各 id に対応する行を Q4_0 から展開し [n_tokens, cols] F32 を `device` 上に作る。
    fn gather(&self, tokens: &[u32], device: &Device) -> Result<Tensor> {
        let blocks_per_row = self.cols / Self::QK;
        let row_bytes = blocks_per_row * Self::BLK_BYTES;
        let mut out = vec![0f32; tokens.len() * self.cols];
        for (ti, &tok) in tokens.iter().enumerate() {
            let base = tok as usize * row_bytes;
            let row = self
                .data
                .get(base..base + row_bytes)
                .ok_or_else(|| candle_core::Error::Msg(format!("PLE row {tok} が範囲外")))?;
            let dst = &mut out[ti * self.cols..(ti + 1) * self.cols];
            for b in 0..blocks_per_row {
                let blk = &row[b * Self::BLK_BYTES..(b + 1) * Self::BLK_BYTES];
                let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..];
                let o = b * Self::QK;
                // ggml Q4_0: qs[j] 下位 nibble→値[j], 上位 nibble→値[j+16]、各 (q-8)*d。
                for j in 0..Self::QK / 2 {
                    dst[o + j] = ((qs[j] & 0x0F) as i32 - 8) as f32 * d;
                    dst[o + j + Self::QK / 2] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        Tensor::from_vec(out, (tokens.len(), self.cols), device)
    }
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    tok_embeddings: Embedding,
    embedding_length: usize,
    n_embd_per_layer: usize,
    // PLE globals
    per_layer_tok_embd: PleEmbd, // Q4_0 のまま CPU 保持 [n_vocab, n_embd_per_layer*n_layer]
    per_layer_model_proj: QMatMul, // [n_embd -> n_embd_per_layer*n_layer]
    per_layer_proj_norm: RmsNorm,  // over n_embd_per_layer
    n_layer: usize,
    layers: Vec<Layer>,
    norm: RmsNorm,
    output: QMatMul,
    final_logit_softcap: Option<f64>,
    device: Device,
    /// GGUF tokenizer metadata 由来の特殊 token (tokenizer.json に依存しない)。
    pub bos_id: u32,
    pub eos_id: u32,
    pub eot_id: Option<u32>,
}

impl ModelWeights {
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let md = &ct.metadata;
        let get = |s: &str| -> Result<&gguf_file::Value> {
            let key = format!("gemma4.{s}");
            md.get(&key)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing metadata {key}")))
        };

        let n_layer = get("block_count")?.to_u32()? as usize;
        let n_embd = get("embedding_length")?.to_u32()? as usize;
        let n_head = get("attention.head_count")?.to_u32()? as usize;
        let n_kv_head = get("attention.head_count_kv")?.to_u32()? as usize;
        let key_length = get("attention.key_length")?.to_u32()? as usize;
        let key_length_swa = get("attention.key_length_swa")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(key_length);
        let rms_eps = get("attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let sliding_window = get("attention.sliding_window")?.to_u32()? as usize;
        let n_embd_per_layer = get("embedding_length_per_layer_input")?.to_u32()? as usize;
        let shared_kv_layers = get("attention.shared_kv_layers")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(0);
        // n_layer_kv_from_start: 先頭からこの数だけが自前 KV を持つ。
        let n_layer_kv_from_start = n_layer.saturating_sub(shared_kv_layers);

        let rope_base = get("rope.freq_base")
            .and_then(|v| v.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQ_BASE);
        let rope_base_swa = get("rope.freq_base_swa")
            .and_then(|v| v.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQ_BASE_SWA);
        let final_logit_softcap = get("final_logit_softcapping")
            .and_then(|v| v.to_f32())
            .ok()
            .filter(|v| *v > 0.0)
            .map(|v| v as f64);

        // 特殊 token は GGUF の tokenizer.ggml.* から (prefix 無し)。
        let token_id = |k: &str| md.get(k).and_then(|v| v.to_u32().ok());
        let bos_id = token_id("tokenizer.ggml.bos_token_id").unwrap_or(2);
        let eos_id = token_id("tokenizer.ggml.eos_token_id").unwrap_or(1);
        let eot_id = token_id("tokenizer.ggml.eot_token_id");

        // sliding_window_pattern: scalar(period) または per-layer array。
        // scalar の場合 (il+1)%period==0 が global。
        let swa_pattern_period = get("attention.sliding_window_pattern")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_SLIDING_WINDOW_PATTERN);
        let is_sliding = |il: usize| -> bool {
            // global layer = period 周期ごと (gemma3 と同じ規約)
            (il + 1) % swa_pattern_period != 0
        };

        let qmm = |reader: &mut R, name: &str| -> Result<QMatMul> {
            let t = ct.tensor(reader, name, device)?;
            QMatMul::from_qtensor(t)
        };
        let rms = |reader: &mut R, name: &str| -> Result<RmsNorm> {
            RmsNorm::from_qtensor(ct.tensor(reader, name, device)?, rms_eps)
        };

        // --- globals ---
        let tok_q = ct.tensor(reader, "token_embd.weight", device)?;
        let tok_embeddings = tok_q.dequantize(device)?;
        let norm = rms(reader, "output_norm.weight")?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(t) => QMatMul::from_qtensor(t)?,
            Err(_) => QMatMul::from_qtensor(ct.tensor(reader, "token_embd.weight", device)?)?, // tied
        };

        // PLE table (262144×10752) は最大のメモリ食い。F32 全展開だと 11.27GB 常駐し、
        // メモリ枯渇で OS ごと落とす主因だった。Q4_0 のまま CPU に持ち (~1.58GB)、forward で
        // 必要行だけ展開する (PleEmbd 参照)。CPU 指定で読むので Metal の buffer pool も汚さない。
        let per_layer_tok_embd =
            PleEmbd::from_qtensor(&ct.tensor(reader, "per_layer_token_embd.weight", &Device::Cpu)?)?;
        let per_layer_model_proj = qmm(reader, "per_layer_model_proj.weight")?;
        let per_layer_proj_norm =
            RmsNorm::from_qtensor(ct.tensor(reader, "per_layer_proj_norm.weight", device)?, rms_eps)?;

        // rope_freqs (global layer の freq_factors)。存在しない GGUF もある。
        let rope_freqs: Option<Vec<f32>> = ct
            .tensor(reader, "rope_freqs.weight", device)
            .ok()
            .and_then(|t| t.dequantize(device).ok())
            .and_then(|t| t.flatten_all().ok())
            .and_then(|t| t.to_vec1::<f32>().ok());

        // 各 SWA 型の「直近の自前 KV layer」を辿るためのカーソル。
        let mut last_own_kv_sliding: Option<usize> = None;
        let mut last_own_kv_global: Option<usize> = None;

        // RoPE table は (head_dim, rope_base, freq_factors) だけで決まり、層タイプは
        // sliding / global の 2 種類しか無い。MAX_SEQ_LEN 長の cos/sin を層ごとに作ると
        // 巨大なメモリを浪費する (E4B = 42 層で cos/sin 計 ~6GB → メモリ枯渇で OS ごと死ぬ)。
        // 2 個だけ作って各層へ clone で共有する。candle の Tensor は Arc 参照なので
        // clone はストレージを複製せず、実体は sliding/global の 2 個のままになる。
        let rotary_sliding = RotaryEmbedding::new(key_length_swa, rope_base_swa, None, device)?;
        let rotary_global =
            RotaryEmbedding::new(key_length, rope_base, rope_freqs.as_deref(), device)?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = format!("blk.{il}");
            let sliding = is_sliding(il);
            let head_dim = if sliding { key_length_swa } else { key_length };
            let owns_kv = il < n_layer_kv_from_start;

            let rotary = if sliding {
                rotary_sliding.clone()
            } else {
                rotary_global.clone()
            };

            let (wk, wv, attn_k_norm) = if owns_kv {
                (
                    Some(qmm(reader, &format!("{p}.attn_k.weight"))?),
                    Some(qmm(reader, &format!("{p}.attn_v.weight"))?),
                    Some(rms(reader, &format!("{p}.attn_k_norm.weight"))?),
                )
            } else {
                (None, None, None)
            };

            // KV 出所: 自前なら自分、共有なら同型の直近自前 KV layer。
            let kv_source = if owns_kv {
                il
            } else if sliding {
                last_own_kv_sliding
                    .or(last_own_kv_global)
                    .unwrap_or(n_layer_kv_from_start.saturating_sub(1))
            } else {
                last_own_kv_global
                    .or(last_own_kv_sliding)
                    .unwrap_or(n_layer_kv_from_start.saturating_sub(1))
            };
            if owns_kv {
                if sliding {
                    last_own_kv_sliding = Some(il);
                } else {
                    last_own_kv_global = Some(il);
                }
            }

            let out_scale = ct
                .tensor(reader, &format!("{p}.layer_output_scale.weight"), device)
                .ok()
                .and_then(|t| t.dequantize(device).ok());

            let per_layer = PerLayer {
                inp_gate: qmm(reader, &format!("{p}.inp_gate.weight"))?,
                proj: qmm(reader, &format!("{p}.proj.weight"))?,
                post_norm: rms(reader, &format!("{p}.post_norm.weight"))?,
            };

            layers.push(Layer {
                attn_norm: rms(reader, &format!("{p}.attn_norm.weight"))?,
                wq: qmm(reader, &format!("{p}.attn_q.weight"))?,
                wo: qmm(reader, &format!("{p}.attn_output.weight"))?,
                attn_q_norm: rms(reader, &format!("{p}.attn_q_norm.weight"))?,
                wk,
                wv,
                attn_k_norm,
                attn_post_norm: rms(reader, &format!("{p}.post_attention_norm.weight"))?,
                mlp: Mlp {
                    gate: qmm(reader, &format!("{p}.ffn_gate.weight"))?,
                    up: qmm(reader, &format!("{p}.ffn_up.weight"))?,
                    down: qmm(reader, &format!("{p}.ffn_down.weight"))?,
                },
                ffn_norm: rms(reader, &format!("{p}.ffn_norm.weight"))?,
                ffn_post_norm: rms(reader, &format!("{p}.post_ffw_norm.weight"))?,
                per_layer,
                out_scale,
                n_head,
                n_kv_head,
                head_dim,
                rms_eps,
                rotary,
                sliding_window: if sliding { Some(sliding_window) } else { None },
                kv_source,
                kv_cache: None,
            });
        }

        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, n_embd),
            embedding_length: n_embd,
            n_embd_per_layer,
            per_layer_tok_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            n_layer,
            layers,
            norm,
            output,
            final_logit_softcap,
            device: device.clone(),
            bos_id,
            eos_id,
            eot_id,
        })
    }

    /// causal mask (+ optional sliding window)。seq_len==1 (decode) では None。
    fn mask(
        &self,
        b_sz: usize,
        seq_len: usize,
        index_pos: usize,
        sliding_window: Option<usize>,
        dtype: DType,
    ) -> Result<Tensor> {
        let dev = &self.device;
        let mask: Vec<u32> = if let Some(w) = sliding_window {
            (0..seq_len)
                .flat_map(|i| {
                    (0..seq_len).map(move |j| if i < j || j + w < i { 0u32 } else { 1u32 })
                })
                .collect()
        } else {
            (0..seq_len)
                .flat_map(|i| (0..seq_len).map(move |j| if i < j { 0u32 } else { 1u32 }))
                .collect()
        };
        let mask = Tensor::from_slice(&mask, (seq_len, seq_len), dev)?;
        let mask = if index_pos > 0 {
            let zeros = Tensor::zeros((seq_len, index_pos), DType::U32, dev)?;
            // 過去位置はすべて可視 (sliding window の過去側 clip は decode では近似)。
            Tensor::cat(&[&zeros.ones_like()?, &mask], D::Minus1)?
        } else {
            mask
        };
        mask.expand((b_sz, 1, seq_len, seq_len + index_pos))?
            .to_dtype(dtype)
    }

    /// PLE 入力を作る: per-layer slice 列 [n_layer] each [n_embd_per_layer, n_tokens]。
    fn project_per_layer(&self, inp_embd: &Tensor, tokens: &[u32]) -> Result<Vec<Tensor>> {
        let n_tokens = tokens.len();
        let npl = self.n_embd_per_layer;

        // token 由来: per_layer_tok_embd を row-gather → [n_tokens, npl*n_layer] → ×√npl。
        // Q4_0 のまま保持した table から必要行だけ展開して device へ (巨大 table を作らない)。
        let tok = self.per_layer_tok_embd.gather(tokens, &self.device)?;
        let tok = (tok * (npl as f64).sqrt())?;
        let tok = tok.reshape((n_tokens, self.n_layer, npl))?;

        // 投影由来: model_proj @ inp_embd → ×1/√n_embd → reshape → proj_norm
        let proj = self.per_layer_model_proj.forward(inp_embd)?; // [n_tokens, npl*n_layer]
        let proj = (proj * (1.0 / (self.embedding_length as f64).sqrt()))?;
        let proj = proj.reshape((n_tokens, self.n_layer, npl))?;
        let proj = self.per_layer_proj_norm.forward(&proj)?;

        // 合算 → ×1/√2
        let combined = ((proj + tok)? * (1.0 / 2f64.sqrt()))?; // [n_tokens, n_layer, npl]

        // layer ごとに slice: [n_tokens, npl]
        let mut out = Vec::with_capacity(self.n_layer);
        for il in 0..self.n_layer {
            out.push(combined.i((.., il, ..))?.contiguous()?);
        }
        Ok(out)
    }

    /// Hidden states for **every** position, `[b, seq, dim]`, just before the final
    /// RMSNorm + lm_head. Shared body of [`forward`](Self::forward) and
    /// [`forward_all`](Self::forward_all).
    fn hidden_states(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b_sz, seq_len) = x.dims2()?;
        let tokens: Vec<u32> = x.i(0)?.to_vec1::<u32>()?;

        let mut h = self.tok_embeddings.forward(x)?;
        h = (h * (self.embedding_length as f64).sqrt())?;

        // PLE 入力 (b_sz=1 前提: niente は単一系列)。
        let per_layer_inputs = self.project_per_layer(&h.i(0)?, &tokens)?;

        // prefill (index_pos==0) で前 turn の KV cache を破棄。
        if index_pos == 0 {
            for l in self.layers.iter_mut() {
                l.kv_cache = None;
            }
        }

        for il in 0..self.n_layer {
            let (n_head, n_kv_head, head_dim, rms_eps, sliding_window, kv_source, owns_kv) = {
                let l = &self.layers[il];
                (
                    l.n_head,
                    l.n_kv_head,
                    l.head_dim,
                    l.rms_eps,
                    l.sliding_window,
                    l.kv_source,
                    l.wk.is_some(),
                )
            };

            let residual = h.clone();
            let xn = self.layers[il].attn_norm.forward(&h)?;

            // Q (全 layer 自前)
            let q = self.layers[il].wq.forward(&xn)?;
            let q = q
                .reshape((b_sz, seq_len, n_head, head_dim))?
                .transpose(1, 2)?;
            let q = self.layers[il].attn_q_norm.forward(&q.contiguous()?)?;
            let q = self.layers[il].rotary.apply(&q, index_pos, seq_len)?;

            // K/V: 自前 layer は計算 → cache へ append。共有 layer は出所 cache を借りる。
            let (k, v) = if owns_kv {
                let k = self.layers[il].wk.as_ref().unwrap().forward(&xn)?;
                let v = self.layers[il].wv.as_ref().unwrap().forward(&xn)?;
                let k = k
                    .reshape((b_sz, seq_len, n_kv_head, head_dim))?
                    .transpose(1, 2)?;
                let v = v
                    .reshape((b_sz, seq_len, n_kv_head, head_dim))?
                    .transpose(1, 2)?;
                let k = self.layers[il].attn_k_norm.as_ref().unwrap().forward(&k.contiguous()?)?;
                let v = rms_norm_no_weight(&v.contiguous()?, rms_eps)?; // V は重み無し RMSNorm
                let k = self.layers[il].rotary.apply(&k, index_pos, seq_len)?;

                let (k, v) = match (&self.layers[il].kv_cache, index_pos > 0) {
                    (Some((kc, vc)), true) => {
                        (Tensor::cat(&[kc, &k], 2)?, Tensor::cat(&[vc, &v], 2)?)
                    }
                    _ => (k, v),
                };
                self.layers[il].kv_cache = Some((k.clone(), v.clone()));
                (k, v)
            } else {
                // 出所 layer はこの forward で既に処理済み (kv_source < il)。
                self.layers[kv_source]
                    .kv_cache
                    .clone()
                    .ok_or_else(|| candle_core::Error::Msg(format!("kv_source {kv_source} empty")))?
            };

            let k = repeat_kv(k, n_head / n_kv_head)?;
            let v = repeat_kv(v, n_head / n_kv_head)?;

            // attention scale = 1.0
            let mut attn = (q.matmul(&k.transpose(2, 3)?)? * ATTENTION_SCALE)?;
            if seq_len > 1 {
                let m = self.mask(b_sz, seq_len, index_pos, sliding_window, attn.dtype())?;
                let neg = Tensor::new(f32::NEG_INFINITY, &self.device)?
                    .to_dtype(attn.dtype())?
                    .broadcast_as(attn.dims())?;
                let m = m.broadcast_as(attn.shape())?;
                attn = m.eq(0u32)?.where_cond(&neg, &attn)?;
            }
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            let out = attn.matmul(&v)?;
            let out = out
                .transpose(1, 2)?
                .reshape((b_sz, seq_len, n_head * head_dim))?;
            let out = self.layers[il].wo.forward(&out)?;
            let out = self.layers[il].attn_post_norm.forward(&out)?;
            let attn_out = (out + residual)?;

            // FFN
            let ff = self.layers[il].ffn_norm.forward(&attn_out)?;
            let ff = self.layers[il].mlp.forward(&ff)?;
            let ff = self.layers[il].ffn_post_norm.forward(&ff)?;
            let mut cur = (ff + &attn_out)?;

            // PLE block: inp_gate → GELU → × per-layer slice → proj → post_norm → 残差
            let pe_in = cur.clone();
            let gate = self.layers[il].per_layer.inp_gate.forward(&cur)?.gelu()?;
            let pli = per_layer_inputs[il].reshape((b_sz, seq_len, self.n_embd_per_layer))?;
            let gated = (gate * pli)?;
            let projd = self.layers[il].per_layer.proj.forward(&gated)?;
            let projd = self.layers[il].per_layer.post_norm.forward(&projd)?;
            cur = (pe_in + projd)?;

            if let Some(scale) = &self.layers[il].out_scale {
                cur = cur.broadcast_mul(scale)?;
            }

            h = cur;
        }

        Ok(h)
    }

    /// Final RMSNorm + lm_head + optional logit soft-cap, applied to whatever positions `h`
    /// carries (`[.., dim]` → `[.., vocab]`).
    fn head(&self, h: &Tensor) -> Result<Tensor> {
        let h = self.norm.forward(h)?;
        let mut logits = self.output.forward(&h)?;
        if let Some(cap) = self.final_logit_softcap {
            logits = ((logits / cap)?.tanh()? * cap)?;
        }
        Ok(logits)
    }

    /// Logits for the **last** position only, `[b, vocab]`. This is the generation path:
    /// it advances the KV cache (incremental decode when `index_pos > 0`).
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let h = self.hidden_states(x, index_pos)?;
        let seq_len = h.dim(1)?;
        let h = h.i((.., seq_len - 1, ..))?;
        self.head(&h)
    }

    /// Logits for **every** position, `[b, seq, vocab]` — for teacher-forced perplexity and
    /// logit-level parity checks. Call with `index_pos = 0` (full-sequence prefill); this is a
    /// one-shot evaluation path and is not meant to be interleaved with the incremental
    /// KV-cache generation done by [`forward`](Self::forward).
    pub fn forward_all(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let h = self.hidden_states(x, index_pos)?;
        self.head(&h)
    }
}

/// 重み無し RMSNorm (Gemma4 の V 正規化、`ggml_rms_norm(x, eps)` 相当)。
fn rms_norm_no_weight(x: &Tensor, eps: f64) -> Result<Tensor> {
    let dim = x.dim(D::Minus1)?;
    let ones = Tensor::ones(dim, x.dtype(), x.device())?;
    candle_nn::ops::rms_norm(&x.contiguous()?, &ones, eps as f32)
}
