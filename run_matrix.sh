#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# Active baseline: peer method, cached metadata only.
exec bash operators/mha/peer_method/run.sh "${1:-smoke}" cached
