#!/usr/bin/env bash
#
# Stage B + C — perplexity and logit-level parity between candle-gemma4 and llama.cpp.
#
# Generates llama.cpp's "kl-divergence base" dump over corpus.txt (its full per-position
# log-prob distributions + the exact token windows it scored), then runs candle over the same
# windows and compares: perplexity (Stage B) and top-1/top-5/KL/Δlogprob (Stage C). Because both
# PPLs come from the same scored positions under one formula, the recomputed llama PPL must equal
# llama-perplexity's printed number — which also confirms the dump parsed correctly.
#
# Usage:
#   MODEL=/path/to/gemma-4-E4B-...Q4_K_XL.gguf \
#   CTX=128 ./verify/stage_bc_parity.sh
#
# Prereqs: cargo build --release --features metal --example parity ; llama.cpp on PATH.
# Note: the .kld dump is large (~0.5 MB per scored position × vocab); it is written to a temp dir.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

: "${MODEL:?set MODEL=/path/to/gemma-4-E4B-...gguf}"
CTX="${CTX:-128}"
NGL="${NGL:-99}"
CORPUS="${CORPUS:-$HERE/corpus.txt}"
PARITY_BIN="$ROOT/target/release/examples/parity"
KLD="${KLD:-${TMPDIR:-/tmp}/candle-gemma4-llama.kld}"

if [ ! -x "$PARITY_BIN" ]; then
  echo "missing $PARITY_BIN — build it first:" >&2
  echo "  cargo build --release --features metal --example parity" >&2
  exit 1
fi
command -v llama-perplexity >/dev/null || { echo "llama-perplexity not on PATH" >&2; exit 1; }

echo "== generating llama.cpp logit dump (ctx=$CTX) =="
llama-perplexity -m "$MODEL" -f "$CORPUS" -c "$CTX" -ngl "$NGL" --no-warmup \
  --kl-divergence-base "$KLD" < /dev/null 2>&1 | grep -iE "Final estimate|chunks" || true

echo ""
echo "== candle vs llama parity over the same windows =="
"$PARITY_BIN" "$KLD" "$MODEL"

rm -f "$KLD"
