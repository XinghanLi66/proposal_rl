#!/usr/bin/env bash
# Synthesize CoT proposals via the local Claude service.
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

# Load local environment (ANTHROPIC_API_KEY etc.) if present — see .env.example
if [[ -f "$REPO/.env" ]]; then set -a; source "$REPO/.env"; set +a; fi
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1

LIMIT=${LIMIT:-}
LOG_DIR=runs/logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/synthesize_cot_$(date +%Y%m%d_%H%M%S).log"

echo "[synthesize_cot] → $LOG"

conda run -n loongflow_ml --no-capture-output \
  python data/synthesize_cot.py \
    --config configs/base.yaml \
    ${LIMIT:+--limit "$LIMIT"} \
  2>&1 | tee "$LOG"

echo "[synthesize_cot] Done."
