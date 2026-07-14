#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# SFT for exp03 — related_work prompt strategy
#   Output → runs/sft/related_work/final
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO"

STRATEGY="related_work"
FINETUNE_MODE=${FINETUNE_MODE:-full}
NGPU=${NGPU:-8}

source "$(dirname "$0")/_sft_lib.sh"
run_sft
