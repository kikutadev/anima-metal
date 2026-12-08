#!/bin/bash
# Compare two or more sequential resident seeds with separate complete generation.
set -euo pipefail
if [ "$#" -ne 12 ]; then
  echo "usage: bench-batch.sh EXE QWEN DIT VAE QWEN_TOKENIZER T5_TOKENIZER PROMPT WIDTH HEIGHT STEPS SEEDS_CSV NEW_DIRECTORY" >&2
  exit 2
fi
exe="$1"; shift
out="${11}"
test ! -e "$out" || { echo "output directory exists" >&2; exit 2; }
mkdir -p "$out"
"$exe" generate-batch "${@:1:10}" "$out/batch" > "$out/batch-cli.json"
IFS=, read -r -a seeds <<< "${10}"
for seed in "${seeds[@]}"; do
  "$exe" generate "${@:1:9}" "$seed" "$out/single-$seed.png" > "$out/single-$seed-cli.json"
  cmp "$out/batch/$seed.png" "$out/single-$seed.png"
  rm "$out/single-$seed.png"
  echo "$seed: PNG byte-identical"
done
