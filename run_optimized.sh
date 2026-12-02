#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODE="${1:-pr3896}"
case "$MODE" in
  pr3896|all) EXTRA=();;
  smoke) EXTRA=(--smoke);;
  *) echo 'Usage: bash run_optimized.sh [pr3896|all|smoke]' >&2
     echo 'Historical experimental modes are archived under operators/mha/history.' >&2
     exit 2;;
esac
: "${ASCEND_HOME_PATH:?Source CANN first}"
source operators/mha/env_recovered.sh
OUT="$(pwd)/results/mha-pr3896/$(date +%Y%m%d-%H%M%S)-$MODE-$$"
mkdir -p "$OUT"
exec > >(tee "$OUT/runner.log") 2>&1
echo "Results: $OUT"
git rev-parse HEAD > "$OUT/revision.txt"
python -m pip freeze > "$OUT/pip-freeze.txt"
npu-smi info > "$OUT/npu-smi.txt"
python operators/mha/pr3896/bench_current.py --output "$OUT/run" "${EXTRA[@]}"
echo "Paste [main-kernel] lines and any exception from $OUT/runner.log."
