#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODE="${1:-smoke}"
case "$MODE" in
  smoke) EXTRA=(--smoke);;
  all) EXTRA=();;
  *) echo 'Usage: bash run_dynamic.sh [smoke|all]' >&2; exit 2;;
esac
: "${ASCEND_HOME_PATH:?Source CANN first}"
source operators/mha/env_recovered.sh
OUT="$(pwd)/results/mha-dynamic/$(date +%Y%m%d-%H%M%S)-$MODE-$$"
mkdir -p "$OUT"
exec > >(tee "$OUT/runner.log") 2>&1
echo "Results: $OUT"
git rev-parse HEAD > "$OUT/revision.txt"
python -m pip freeze > "$OUT/pip-freeze.txt"
npu-smi info > "$OUT/npu-smi.txt"
python operators/mha/pr3896/check_dynamic.py --output "$OUT/reuse"
python operators/mha/pr3896/bench_current.py --dynamic --output "$OUT/bench" "${EXTRA[@]}"
echo 'Paste [dynamic-reuse], [main-kernel] lines and any exception from runner.log.'
