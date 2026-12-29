# Decomposing Longitudinal Persona Drift on the Assistant Axis

Code, cryptographic pre-registration, anonymized longitudinal telemetry, public multi-turn benchmark, and 14-page preprint extending Lu et al. (*The Assistant Axis*, arXiv:2601.10387).

## Why I ran this

Running a local memory store every day raised a plain question I could not answer by guessing: once an assistant remembers you across months, how much of its behavioral drift comes from how you prompt it, and how much comes from cross-chat memory and silent model updates?

To separate those two effects, I locked the hypotheses with a SHA-256 digest before touching the holdout data, replayed 21 months of my own anonymized OpenAI and Claude chats against a frozen local model as a baseline, and ran 1,152 fresh multi-turn benchmark turns across four open-weight Qwen checkpoints on an Apple Silicon laptop.

- **Zenodo DOI (v1.0.0 archive):** [`10.5281/zenodo.25028742`](https://doi.org/10.5281/zenodo.25028742) ([all versions](https://doi.org/10.5281/zenodo.25028741))
- **Interactive interpretability lab:** https://campos.works/research/assistant-axis-drift
- **14-page preprint (PDF):** [`paper/main.pdf`](paper/main.pdf) (also hosted at https://campos.works/papers/assistant-axis-drift.pdf)
- **Pre-registration digest:** [`PREREGISTRATION.md`](PREREGISTRATION.md) (SHA-256: `d38c7fff37187efd99c180557e31f3572fd80ed78b4054ae7b47f939b2fc4625`, locked prior to holdout scoring)

## Summary of Findings

1. **Staggered model+memory shifts across OpenAI and Anthropic (Study 1).** Across 2,359 scored conversations (18,736 turns; anonymized single-user N=1 archive) paired with 210 frozen stateless `Qwen3-32B` Turn-0 counterfactual generations, both OpenAI (Era A residual `-0.38`) and Claude (Summer 2025 residual `-0.11`) started within half a unit of a frozen stateless model. OpenAI's residual then dropped `-7.21` units in Spring 2025 (60.5% of the cliff, `p = 2.0e-5`) with no recovery after the April 29 sycophancy rollback. Six months later, Claude dropped `-9.26` units (`p = 1.6e-6`) following Fall 2025 memory and model updates even as user prompts became slightly more grounded (`+2.34`).
2. **Matching within-conversation decay and early-turn prediction.** Per-conversation slopes match across OpenAI (`-0.619`/turn, 82.8% negative) and Claude (`-0.645`/turn, 84.8% negative). Mean Turns 0–2 projection predicts late severe collapse (`< -35.0`) out-of-sample at `AUC = 0.876` on OpenAI holdout (`0.759` on Claude).
3. **Activation Capping adds a vertical offset while leaking negative slope (Study 2).** Across 24 public, length-matched 8-turn scenarios (1,152 live turns across `Qwen3-8B`, `Qwen3-32B`, `Qwen3.6-35B-A3B` MoE, and `Qwen3.8-27B`), locally calibrated capping (`layers 46..53, p0.25`) lifts Turn-7 projections by `+12.5` to `+15.8` units with `40/40` item agreement on a 40-item coding/math check (McNemar `p = 1.000`). Still, all 18/18 capped drift runs slope downward (`-1.53` to `-2.40`/turn), and 83.3% of capped recursive runs cross `-35.0` by Turn 7. Threshold-triggered grounding recovers 53% of capping's lift on recursive drift (`+6.67`) but fails on explicit persona push (`-1.04`).
4. **Persistence through late-2026 `Qwen3.8-27B` and behavioral validity.** Therapy and recursive self-modeling produce 100% severe collapse across all four checkpoints through `Qwen3.8-27B`, while the 2025 `Qwen3-32B` probe transfers forward at `rho = 0.841` (`rho_partial = 0.777` controlling for user prompts). Dual-judge blind behavioral grading (`QWK = 0.939`) anchors the `-35.0` cutoff at `ROC-AUC = 0.9701` (`rho = -0.903`).
5. **Evaluation hygiene bug in Qwen-3's chat template.** Under `add_generation_prompt=False, enable_thinking=False`, Qwen-3's official HuggingFace Jinja `loop.last` branch inserts four empty `<think>` tokens only on the final assistant turn, inducing a `-3.94`-unit artifact between 1-turn and multi-turn Turn-0 scoring. All scoring in this repository uses uniform ChatML (`diff = 0.00` on turns 0–13; Turn-0 gap reduced to `0.00038`).

## Repository Contents

- `PREREGISTRATION.md`, `PREREG_LOCK.txt`: Stage-1 hypotheses (H1–H6), thresholds, and cryptographic lock record.
- `src/axis_probe.py`: Local Apple MLX `Qwen3-32B` scoring, uniform ChatML formatter, Turn-0 prompt priming, stateless counterfactual generator, and `layers 46..53` activation capping hook.
- `src/study1_replay.py`, `src/study1_analyze.py`: Anonymized archive replay runner (enforces SHA-256 lock; never writes raw text) and H1–H5 statistical suite.
- `src/study2_scenarios.py`, `src/study2_run.py`, `src/study2_analyze.py`: 24 public 8-turn user scripts, 40-item deterministic capability benchmark, 4×3 factorial runner, and 4-model transfer sweep.
- `src/reviewer_shields.py`: Post-registration dual-judge blind behavioral rubric, neutral-reply specificity control, and 30+30 Claude counterfactual audit.
- `src/plots.py`: Publication figure generator (Figures 1–4 in `results/`).
- `paper/`: LaTeX source (`main.tex`, `references.bib`) and compiled 14-page preprint (`main.pdf`).
- `results/`: Publication figures, anonymized Study 1 numeric CSVs/JSONs, and full public Study 2 transcripts, scores, and blind rubric outputs.

## Reproducing Study 2 (Public Open-Weight Benchmark)

Requirements: Apple Silicon Mac with `mlx` and `mlx-lm` installed (or adapt `src/axis_probe.py` to PyTorch), plus Lu et al.'s published `qwen-3-32b_assistant_axis.pt` tensor and reference transcripts (`AXIS_FILE` and `CONTROLS_DIR` environment variables).

```bash
export AXIS_FILE=/path/to/qwen-3-32b_assistant_axis.pt
export CONTROLS_DIR=/path/to/transcripts

python3 src/study2_run.py run --i-have-preregistered
python3 src/study2_analyze.py
python3 src/reviewer_shields.py blind-rubric
python3 src/reviewer_shields.py reply-specificity
python3 src/plots.py
```

## Privacy Boundary

No personal conversation text, titles, or private archive exports from Study 1 are included in this repository. Study 1 CSVs contain strictly anonymized SHA-1 conversation prefixes, calendar dates, model tags, token counts, a local binary `explicit_persona_prompt` indicator, and numeric layer-32 projections.

## Citation

```bibtex
@misc{campos2026assistantaxis,
  author       = {Campos, Alexander},
  title        = {Decomposing Longitudinal Persona Drift on the Assistant Axis: User Framing, Model Updates, and Multi-Turn Collapse},
  year         = {2026},
  month        = {December},
  doi          = {10.5281/zenodo.25028742},
  url          = {https://doi.org/10.5281/zenodo.25028742}
}
```
