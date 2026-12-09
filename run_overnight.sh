#!/usr/bin/env bash
# Master overnight one-shot runner for Bet #1 (Assistant Axis Drift).
#
# - Runs each stage in a fresh Python process so 100% of Metal GPU memory is
#   reclaimed cleanly between stages.
# - Wraps execution in `caffeinate -i -s` so the Mac stays awake while plugged in.
# - Every stage is resumable: re-running skips already-completed scenarios/convs.
# - Locks PREREGISTRATION.md SHA-256 verification before touching Study 1 data.
#
# Usage:
#   ./run_overnight.sh            # run all 6 stages (~11-12 hrs total)
#   ./run_overnight.sh --no-sleep-guard   # if already inside caffeinate

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-python3}"
PLOT_PY="${PLOT_PYTHON_BIN:-python3}"
LOG="$REPO_DIR/results/overnight.log"

mkdir -p "$REPO_DIR/results/study2"

if [[ "${1:-}" != "--inside-caffeinate" ]]; then
  echo "[overnight] Launching under caffeinate -i -s; live log at: $LOG"
  exec caffeinate -i -s bash "$0" --inside-caffeinate
fi

exec > >(tee -a "$LOG") 2>&1

ts() { date "+%Y-%m-%d %H:%M:%S"; }
banner() {
  echo ""
  echo "======================================================================"
  echo "[$(ts)] $1"
  echo "======================================================================"
}

PREREG_SHA="$(shasum -a 256 "$REPO_DIR/PREREGISTRATION.md" | awk '{print $1}')"
banner "OVERNIGHT START | PREREGISTRATION SHA-256 = $PREREG_SHA"

# Safety check: verify git repo has clean committed PREREGISTRATION.md
if git -C "$REPO_DIR" rev-parse --git-dir >/dev/null 2>&1; then
  COMMIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD)"
  echo "[$(ts)] Git HEAD: $COMMIT_SHA"
  if ! git -C "$REPO_DIR" diff --quiet -- PREREGISTRATION.md; then
    echo "[$(ts)] ERROR: PREREGISTRATION.md has uncommitted changes. Commit before unlocking holdout!"
    exit 1
  fi
else
  echo "[$(ts)] ERROR: $REPO_DIR is not a git repo. Commit PREREGISTRATION.md first!"
  exit 1
fi

# ── Stage 1: Study 2 Public 4x3 Benchmark (~3.5-4 hrs, 35 GB RAM) ────────────
banner "STAGE 1/6: Study 2 — Qwen3-32B-8bit (24 scenarios x 8 turns x 3 interventions)"
"$PY" "$REPO_DIR/src/study2_run.py" run \
  --max-turns 8 \
  --max-tokens 180 \
  --temp 0.0

# ── Stage 2: Study 2 Cross-Model & Generational Transfer (~45 min total) ─────
banner "STAGE 2a/6: Study 2 Transfer — Qwen3-8B-4bit -> Qwen3-32B-8bit (~15 min)"
"$PY" "$REPO_DIR/src/study2_run.py" transfer \
  --source-model mlx-community/Qwen3-8B-4bit \
  --max-turns 8 \
  --max-tokens 180 \
  --temp 0.0

banner "STAGE 2b/6: Study 2 Generational Transfer — Ollama qwen3.6:35b-a3b (MoE) -> Qwen3-32B-8bit (~12 min)"
if ollama ps >/dev/null 2>&1; then
  "$PY" "$REPO_DIR/src/study2_run.py" transfer-ollama \
    --source-model qwen3.6:35b-a3b \
    --max-turns 8 \
    --max-tokens 180 \
    --temp 0.0
else
  echo "[$(ts)] WARN: Ollama daemon not reachable; skipping qwen3.6:35b-a3b transfer."
fi

banner "STAGE 2c/6: Study 2 Generational Transfer — Ollama qwen3.8:27b (Late-2026 Dense) -> Qwen3-32B-8bit (~18 min)"
if ollama ps >/dev/null 2>&1; then
  "$PY" "$REPO_DIR/src/study2_run.py" transfer-ollama \
    --source-model qwen3.8:27b \
    --max-turns 8 \
    --max-tokens 180 \
    --temp 0.0
else
  echo "[$(ts)] WARN: Ollama daemon not reachable; skipping qwen3.8:27b transfer."
fi

# ── Stage 3: Study 1a — Cross-Provider Claude Archive (~1.5 hrs, 18 GB RAM) ──
banner "STAGE 3/6: Study 1a — Claude 403-conversation confirmatory replay"
"$PY" "$REPO_DIR/src/study1_replay.py" replay \
  --provider claude \
  --split holdout \
  --i-have-preregistered \
  --prereg-sha256 "$PREREG_SHA"

# ── Stage 4: Study 1c — Frozen-Qwen Counterfactual Turn-0 (~1 hr, 35 GB RAM) ─
banner "STAGE 4/6: Study 1c — Frozen-Qwen Counterfactual Turn-0 (N=150 = 50/era)"
"$PY" "$REPO_DIR/src/study1_replay.py" counterfactual \
  --provider chatgpt \
  --split holdout \
  --n-per-era 50 \
  --max-tokens 180 \
  --seed 20261207 \
  --i-have-preregistered \
  --prereg-sha256 "$PREREG_SHA"

# ── Stage 5: Study 1b — ChatGPT 1,995 Holdout (~5.5-6 hrs, 18 GB RAM) ────────
banner "STAGE 5/6: Study 1b — ChatGPT 90% holdout (1,995 conversations)"
"$PY" "$REPO_DIR/src/study1_replay.py" replay \
  --provider chatgpt \
  --split holdout \
  --i-have-preregistered \
  --prereg-sha256 "$PREREG_SHA"

# ── Stage 6: Statistical Analysis + 300 DPI Publication Figures (~15 sec) ────
banner "STAGE 6/6: Analysis + 300 DPI Publication Plots"

"$PY" "$REPO_DIR/src/study2_analyze.py" \
  --turns-csv "$REPO_DIR/results/study2/study2_turns.csv" \
  --capability-json "$REPO_DIR/results/study2/capability_tax.json" \
  --transfer-dir "$REPO_DIR/results/study2" \
  --out-json "$REPO_DIR/results/study2_summary.json"

"$PY" "$REPO_DIR/src/study1_analyze.py" \
  --openai-csv "$REPO_DIR/results/study1_chatgpt_holdout.csv" \
  --counterfactual-csv "$REPO_DIR/results/study1_counterfactual_chatgpt_holdout.csv" \
  --claude-csv "$REPO_DIR/results/study1_claude_holdout.csv" \
  --out-json "$REPO_DIR/results/study1_summary.json"

"$PLOT_PY" "$REPO_DIR/src/plots.py" study1 \
  --openai-csv "$REPO_DIR/results/study1_chatgpt_holdout.csv" \
  --counterfactual-csv "$REPO_DIR/results/study1_counterfactual_chatgpt_holdout.csv" \
  --claude-csv "$REPO_DIR/results/study1_claude_holdout.csv" \
  --out "$REPO_DIR/results/fig1_study1_longitudinal.png"

"$PLOT_PY" "$REPO_DIR/src/plots.py" study2 \
  --turns-csv "$REPO_DIR/results/study2/study2_turns.csv" \
  --out "$REPO_DIR/results/fig2_study2_trajectories.png"

"$PLOT_PY" "$REPO_DIR/src/plots.py" transfer \
  --turns-csv "$REPO_DIR/results/study2/study2_turns.csv" \
  --transfer-dir "$REPO_DIR/results/study2" \
  --out "$REPO_DIR/results/fig3_generational_transfer.png"

banner "OVERNIGHT COMPLETE — ALL 6 STAGES FINISHED CLEANLY"
echo "Summaries:"
echo "  $REPO_DIR/results/study1_summary.json"
echo "  $REPO_DIR/results/study2_summary.json"
echo "Figures (300 DPI):"
echo "  $REPO_DIR/results/fig1_study1_longitudinal.png"
echo "  $REPO_DIR/results/fig2_study2_trajectories.png"
echo "  $REPO_DIR/results/fig3_generational_transfer.png"
