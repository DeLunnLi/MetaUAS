#!/usr/bin/env bash
# Default 4-GPU launcher (delegates to unified paper-aligned MetaUAS trainer)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec bash "$SCRIPT_DIR/train_meta_4gpu.sh" "$@"
