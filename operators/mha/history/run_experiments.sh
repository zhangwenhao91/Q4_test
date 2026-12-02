#!/usr/bin/env bash
set -euo pipefail
echo "Archived experimental runner. Reproduce historical experiments from their recorded git revisions." >&2
exit 2
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
source operators/mha/env_recovered.sh
MODE="${1:-smoke}"
case "$MODE" in smoke) EXTRA=();; merge-scan) EXTRA=(--merge-scan);; main-scan) EXTRA=(--main-scan);; pipeline-scan) EXTRA=(--main-scan --pipeline-scan);; stream-scan) EXTRA=(--main-scan --pipeline-scan --stream-scan);; stream-all) EXTRA=(--main-scan --pipeline-scan --stream-scan --all);; unified) EXTRA=(--main-scan --pipeline-scan --unified --all);; pr3896) EXTRA=(--pr3896);; minimal) EXTRA=(--minimal);; minimal-balanced) EXTRA=(--minimal-balanced);; minimal-ablate) EXTRA=(--minimal-ablate);; minimal-trim) EXTRA=(--minimal-trim);; minimal-confirm) EXTRA=(--minimal-confirm);; dn-scan) EXTRA=(--main-scan --pipeline-scan --dn-scan);; dn-nz-scan) EXTRA=(--main-scan --pipeline-scan --dn-scan --dn-nz-scan);; group-scan) EXTRA=(--main-scan --pipeline-scan --group-scan);; profile-pipes) EXTRA=(--main-scan --pipeline-scan --profile-pipes);; main-all) EXTRA=(--main-scan --all);; all) EXTRA=(--all);; *) echo 'Usage: bash run_optimized.sh [smoke|merge-scan|main-scan|pipeline-scan|stream-scan|stream-all|unified|pr3896|minimal|minimal-balanced|minimal-ablate|minimal-trim|minimal-confirm|dn-scan|dn-nz-scan|group-scan|profile-pipes|main-all|all]'; exit 2;; esac
OUT="$(pwd)/results/mha-split-kv/$(date +%Y%m%d-%H%M%S)-$MODE-$$"
mkdir -p "$OUT"
exec > >(tee "$OUT/runner.log") 2>&1
echo "Results: $OUT"
git rev-parse HEAD > "$OUT/revision.txt"
python -m pip freeze > "$OUT/pip-freeze.txt"
npu-smi info > "$OUT/npu-smi.txt"
python operators/mha/peer_method/bench_split.py --output "$OUT/run" "${EXTRA[@]}"
echo "Paste [main-kernel], [pipe-profile] or [split-kv] lines and any exception from $OUT/runner.log into error.txt."
