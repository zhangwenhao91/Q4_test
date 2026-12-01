#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
source operators/mha/env_recovered.sh
MODE="${1:-smoke}"
case "$MODE" in smoke|all) ;; *) echo 'Usage: run.sh [smoke|all]'; exit 2;; esac
METADATA="${2:-per_call}"
case "$METADATA" in cached|per_call) ;; *) echo 'Metadata must be cached or per_call'; exit 2;; esac
export MHA_FA_METADATA_MODE="$METADATA"
OUT="${Q4_RESULT_DIR:-$(pwd)/results/mha-peer/$(date +%Y%m%d-%H%M%S)-$MODE-$METADATA-$$}"
mkdir -p "$OUT"
exec > >(tee "$OUT/runner.log") 2>&1
echo "Results: $OUT; metadata=$METADATA"
printf '%s\n' "$METADATA" > "$OUT/metadata_mode.txt"
python - <<'PY'
import hashlib, json
from pathlib import Path
p = Path('operators/mha/peer_method')
m = json.loads((p/'upstream/source.json').read_text())
for directory, key in [('upstream','files'), ('tests','adapted_sha256')]:
    for name, digest in m[key].items():
        if hashlib.sha256((p/directory/name).read_bytes()).hexdigest() != digest:
            raise SystemExit('Source checksum mismatch: '+directory+'/'+name)
print('Peer source and execution copy checksums passed')
PY
git rev-parse HEAD > "$OUT/revision.txt"
git status --short >> "$OUT/revision.txt"
python -m pip freeze > "$OUT/pip-freeze.txt"
npu-smi info > "$OUT/npu-smi.txt"
python - <<'PY' | tee "$OUT/device.txt"
import torch, torch_npu, tilelang
import cann_ops_transformer
print('torch',torch.__version__, 'torch_npu',torch_npu.__version__, 'tilelang',tilelang.__version__)
print(torch.npu.get_device_properties(0))
print('AC Python bridge:', cann_ops_transformer.__file__)
PY
# Preserve the peer defaults: msprof_detail (TL/SDPA), msprof (AC comparison),
# 30/500 and 2/5 warmup/repeat respectively, one AC comparison round.
unset MHA_BENCH_BACKEND MHA_BENCH_TORCH MHA_FA_BASELINE MHA_FA_ROUNDS MHA_FA_ASSERT_FASTER
TESTS=operators/mha/peer_method/tests
if [[ "$MODE" == smoke ]]; then
  python -m pytest -c "$TESTS/pytest.ini" "$TESTS/test_mha.py" -v -s \
    -k 'correctness and static_q4096-k4096' --junitxml="$OUT/correctness.xml"
  python -m pytest -c "$TESTS/pytest.ini" "$TESTS/test_mha_baseline.py" -v -s \
    -k 'sta_q4096-k4096' --junitxml="$OUT/baseline.xml"
else
  python -m pytest -c "$TESTS/pytest.ini" "$TESTS/test_mha.py" -v -s \
    --junitxml="$OUT/correctness.xml"
  python -m pytest -c "$TESTS/pytest.ini" "$TESTS/test_mha_baseline.py" -v -s \
    --junitxml="$OUT/baseline.xml"
fi
python operators/mha/peer_method/check_results.py --input "$OUT" | tee "$OUT/summary.txt"
echo "Completed: $OUT/runner.log and $OUT/summary.txt"
