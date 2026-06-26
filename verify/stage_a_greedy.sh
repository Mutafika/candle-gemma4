#!/usr/bin/env bash
#
# Stage A — greedy (argmax) token-parity between candle-gemma4 and llama.cpp.
#
# Runs the SAME gguf through both engines in greedy mode (temperature 0, no penalties) on
# each prompt in prompts.txt and diffs the generated text. Greedy is deterministic, so an
# exact match for N tokens means argmax agreed at every position — a strong (if coarse)
# signal that the forward graph is correct. Tiny quant-kernel rounding can cause *harmless*
# late divergence; treat early divergence as the real failure signal.
#
# Usage:
#   MODEL=/path/to/gemma-4-E4B-it-...Q4_K_XL.gguf \
#   TOK=/path/to/tokenizer-gemma4.json \
#   N=64 ./verify/stage_a_greedy.sh
#
# Prereqs: cargo build --release --features metal --example greedy ; llama.cpp on PATH.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

: "${MODEL:?set MODEL=/path/to/gemma-4-E4B-...gguf}"
: "${TOK:?set TOK=/path/to/tokenizer-gemma4.json}"
N="${N:-64}"
NGL="${NGL:-99}"
GREEDY_BIN="$ROOT/target/release/examples/greedy"

if [ ! -x "$GREEDY_BIN" ]; then
  echo "missing $GREEDY_BIN — build it first:" >&2
  echo "  cargo build --release --features metal --example greedy" >&2
  exit 1
fi
command -v llama-completion >/dev/null || { echo "llama-completion not on PATH" >&2; exit 1; }

# Canonicalize for comparison: drop llama's literal "[end of text]" EOS marker, strip
# trailing whitespace per line, and drop trailing blank lines (llama appends some). Portable
# (BSD/macOS awk + sed); after this the generated text must match exactly.
norm() {
  sed -e 's/\[end of text\]//g' -e 's/[[:space:]]*$//' \
    | awk '{ a[NR] = $0; if ($0 != "") last = NR } END { for (i = 1; i <= last; i++) print a[i] }'
}

pass=0; fail=0
while IFS= read -r prompt || [ -n "$prompt" ]; do
  [ -z "$prompt" ] && continue

  candle="$("$GREEDY_BIN" "$MODEL" "$TOK" "$prompt" "$N" 2>/dev/null \
            | sed -n '/^# text:/,$p' | tail -n +2 | norm)"
  llama="$(llama-completion -m "$MODEL" -p "$prompt" -n "$N" --temp 0 -ngl "$NGL" \
            -no-cnv --no-warmup --no-display-prompt < /dev/null 2>/dev/null | norm)"

  if [ "$candle" = "$llama" ]; then
    echo "PASS  ${prompt}"
    pass=$((pass + 1))
  else
    echo "FAIL  ${prompt}"
    echo "  --- candle ---"; printf '%s\n' "$candle" | sed 's/^/  /'
    echo "  --- llama  ---"; printf '%s\n' "$llama"  | sed 's/^/  /'
    fail=$((fail + 1))
  fi
done < "$HERE/prompts.txt"

echo ""
echo "Stage A: ${pass} passed, ${fail} failed  (n=${N} greedy tokens each)"
[ "$fail" -eq 0 ]
