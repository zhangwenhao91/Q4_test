#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${ASCEND_HOME_PATH:?Source CANN first}"
source operators/mha/env_recovered.sh
STAMP="$(date +%Y%m%d-%H%M%S)-$$"
OUT="$(pwd)/results/mha-timeline/$STAMP"
mkdir -p "$OUT"
exec > >(tee "$OUT/runner.log") 2>&1
echo "Timeline results: $OUT"
git rev-parse HEAD > "$OUT/revision.txt"
PYTHON="$(command -v python)"
MSPROF="$(command -v msprof)"
"$MSPROF" op --version > "$OUT/tool-version.txt" 2>&1
"$MSPROF" op --help > "$OUT/tool-help.txt" 2>&1
for impl in peer_original gqa_s2_kv2_s2buf; do
  mkdir -p "$OUT/$impl"
  "$PYTHON" operators/mha/peer_method/timeline_app.py --implementation "$impl" \
    --mode validate --output "$OUT/$impl/validate"
  "$MSPROF" op "--output=$OUT/$impl/op" --aic-metrics=Default,PipeTimeline \
    --kernel-name=main_kernel --launch-count=1 --warm-up=50 --replay-mode=kernel --mstx=false \
    "$PYTHON" "$(pwd)/operators/mha/peer_method/timeline_app.py" --implementation "$impl" \
    --mode capture --output "$OUT/$impl/app"
done
python operators/mha/peer_method/export_timeline.py --input "$OUT" \
  --output "captures/mha-timeline-$STAMP" | tee "$OUT/summary.txt"
echo "Paste summary.txt and commit the printed captures directory for analysis."
