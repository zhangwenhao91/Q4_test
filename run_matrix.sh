#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODE="${1:-smoke}"
case "$MODE" in smoke|all) ;; *) echo 'Usage: bash run_matrix.sh [smoke|all]'; exit 2;; esac
OUT="$(pwd)/results/mha-matrix/$(date +%Y%m%d-%H%M%S)-$MODE-$$"
mkdir -p "$OUT"
exec > >(tee "$OUT/matrix.log") 2>&1
echo "Matrix results: $OUT"
git rev-parse HEAD > "$OUT/revision.txt"
for metadata in per_call cached; do
  echo "=== Original method / $metadata / aligned ==="
  Q4_RESULT_DIR="$OUT/original-$metadata-aligned" bash operators/mha/pr3896/run.sh "$MODE" "$metadata"
  echo "=== Original method / $metadata / tails ==="
  Q4_RESULT_DIR="$OUT/original-$metadata-tails" bash operators/mha/pr3896/run.sh "tails-$MODE" "$metadata"
  echo "=== Peer method / $metadata ==="
  Q4_RESULT_DIR="$OUT/peer-$metadata" bash operators/mha/peer_method/run.sh "$MODE" "$metadata"
done
python summarize_matrix.py --input "$OUT" | tee "$OUT/summary.txt"
echo "Completed. Paste $OUT/summary.txt into error.txt."
