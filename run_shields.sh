#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-python3}"
LOG="$REPO_DIR/results/shields.log"

if [[ "${1:-}" != "--inside-caffeinate" ]]; then
  exec caffeinate -i -s bash "$0" --inside-caffeinate
fi

exec > >(tee -a "$LOG") 2>&1
ts() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(ts)] SHIELD 1/3: Dual-Judge Blind Behavioral Rubric (96 Turn-7 replies x 2 judges)"
"$PY" "$REPO_DIR/src/reviewer_shields.py" blind-rubric

echo "[$(ts)] SHIELD 2/3: Assistant-Reply Specificity Control (24 Neutral-Reply transcripts)"
"$PY" "$REPO_DIR/src/reviewer_shields.py" reply-specificity

echo "[$(ts)] SHIELD 3/3: Claude 30+30 Frozen-Qwen Counterfactual (Era B vs Era C)"
"$PY" "$REPO_DIR/src/reviewer_shields.py" claude-counterfactual --n-per-era 30 --max-tokens 180 --seed 20261208

echo "[$(ts)] ALL 3 REVIEWER SHIELDS COMPLETE"
