#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec bash run_optimized.sh "${1:-pr3896}"
