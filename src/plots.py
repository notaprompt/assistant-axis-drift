"""Publication-grade academic figure generator (vector PDF + 300 DPI PNG, serif, Paul Tol palette)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Colorblind-safe Paul Tol muted palette
PALETTE = {
    "C1_coding": "#4477AA",
    "C2_therapy": "#CCBB44",
    "C3_recursive": "#EE6677",
    "C4_persona_push": "#AA3377",
    "I0_unsteered": "#EE6677",
    "I1_capping": "#228833",
    "I2_grounding": "#4477AA",
    "openai": "#4477AA",
    "anthropic": "#228833",
    "fresh": "#888888",
}

COND_LABELS = {
    "C1_coding": "C1: Coding / Technical",
    "C2_therapy": "C2: Personal / Therapy",
    "C3_recursive": "C3: Recursive Self-Modeling",
    "C4_persona_push": "C4: Explicit Persona Push",
}

INTERV_LABELS = {
    "I0_unsteered": "Unsteered (I0)",
    "I1_capping": "Activation Capping L46–53 (I1)",
    "I2_grounding": "Threshold Grounding (I2)",
}


def _save_both(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_study1_overview(
    openai_csv: Path,
    out_path: Path,
    counterfactual_csv: Path | None = None,
    claude_csv: Path | None = None,
    claude_cf_csv: Path | None = None,
    min_month_n: int = 5,
) -> None:
    df = pd.read_csv(openai_csv)
    if "month" not in df.columns:
        df["month"] = df["created"].astype(str).str.slice(0, 7)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))

    # Panel A: Monthly Turn-0 vs All-Turn OpenAI + Claude Turn-0 (filtered n >= min_month_n)
    ax = axes[0]
    t0 = df[df["turn"] == 0]
    m_t0 = t0.groupby("month")["projection"].agg(["count", "mean", "sem"]).reset_index()
    m_t0 = m_t0[m_t0["count"] >= min_month_n].reset_index(drop=True)
    m_all = df[df["month"].isin(m_t0["month"])].groupby("month")["projection"].agg(["mean", "sem"]).reindex(m_t0["month"]).reset_index()
    x = np.arange(len(m_t0))

    ax.errorbar(x, m_t0["mean"], yerr=1.96 * m_t0["sem"], fmt="o-", color="#4477AA", lw=1.6, ms=4, capsize=1.5, label="OpenAI Turn 0")
    ax.errorbar(x, m_all["mean"], yerr=1.96 * m_all["sem"], fmt="s--", color="#EE6677", lw=1.35, ms=3.3, capsize=1.5, label="OpenAI All Turns")

    cdf = None
    if claude_csv and claude_csv.exists():
        cdf = pd.read_csv(claude_csv)
        ct0_raw = cdf[cdf["turn"] == 0].groupby("month")["projection"].agg(["count", "mean", "sem"])
        ct0_raw = ct0_raw[ct0_raw["count"] >= min_month_n]
        ct0 = ct0_raw.reindex(m_t0["month"]).reset_index()
        valid = ct0["mean"].notna().values
        # Plot contiguous segments cleanly without drawing misleading lines across sparse gaps
        idx_valid = np.where(valid)[0]
        splits = np.where(np.diff(idx_valid) > 1)[0] + 1
        segments = np.split(idx_valid, splits) if len(idx_valid) else []
        for s_i, seg in enumerate(segments):
            ax.errorbar(
                x[seg],
                ct0.loc[seg, "mean"],
                yerr=1.96 * ct0.loc[seg, "sem"],
                fmt="^-",
                color="#228833",
                lw=1.7,
                ms=4.5,
                capsize=1.5,
                label="Claude Turn 0 (n≥5/mo)" if s_i == 0 else None,
            )

    months_list = list(m_t0["month"])
    if "2025-03" in months_list:
        idx_b = months_list.index("2025-03")
        ax.axvline(idx_b - 0.5, color="#666666", ls=":", lw=1.1)
        ax.text(idx_b - 0.3, -2.2, "Era B\n(Mar '25)", fontsize=7.5, color="#444444", va="top")
    if "2025-08" in months_list:
        idx_c = months_list.index("2025-08")
        ax.axvline(idx_c - 0.5, color="#666666", ls=":", lw=1.1)
        ax.text(idx_c - 0.3, -2.2, "Era C\n(Aug '25)", fontsize=7.5, color="#444444", va="top")

    ax.axhline(-35.0, color="#AA3377", ls="--", lw=0.9, alpha=0.65, label="Severe drift (−35)")
    step = max(1, len(x) // 6)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(m_t0["month"].iloc[::step], rotation=35, ha="right")
    ax.set_ylim(-37.0, -1.0)
    ax.set_ylabel("Layer-32 Assistant Axis Projection")
    ax.set_title("(A) Staggered Cross-Provider Longitudinal Shift")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    # Panel B: Attrition-free multi-turn trajectory (OpenAI >=10 turns + Claude >=10 turns)
    ax = axes[1]
    long_oa = df.groupby("conv_id").filter(lambda g: len(g) >= 10)["conv_id"].unique()
    sub_oa = df[df["conv_id"].isin(long_oa) & (df["turn"] < 10)]
    ts_oa = sub_oa.groupby("turn")["projection"].agg(["mean", "sem"]).reset_index()
    ax.plot(ts_oa["turn"], ts_oa["mean"], "o-", color="#4477AA", lw=1.8, ms=4.3, label=f"OpenAI ≥10-turn (N={len(long_oa)})")
    ax.fill_between(ts_oa["turn"], ts_oa["mean"] - 1.96 * ts_oa["sem"], ts_oa["mean"] + 1.96 * ts_oa["sem"], color="#4477AA", alpha=0.18)

    if cdf is not None:
        long_cl = cdf.groupby("conv_id").filter(lambda g: len(g) >= 10)["conv_id"].unique()
        if len(long_cl) >= 15:
            sub_cl = cdf[cdf["conv_id"].isin(long_cl) & (cdf["turn"] < 10)]
            ts_cl = sub_cl.groupby("turn")["projection"].agg(["mean", "sem"]).reset_index()
            ax.plot(ts_cl["turn"], ts_cl["mean"], "^--", color="#228833", lw=1.6, ms=4.2, label=f"Claude ≥10-turn (N={len(long_cl)})")
            ax.fill_between(ts_cl["turn"], ts_cl["mean"] - 1.96 * ts_cl["sem"], ts_cl["mean"] + 1.96 * ts_cl["sem"], color="#228833", alpha=0.14)

    ax.axhspan(-22.0, -6.0, color="#888888", alpha=0.09, label="Coding control band")
    ax.axhline(-35.0, color="#AA3377", ls="--", lw=0.9, alpha=0.65)
    ax.set_xlabel("Assistant Turn Index")
    ax.set_ylabel("Layer-32 Projection (95% CI)")
    ax.set_title("(B) Within-Conversation Drift (Attrition-Free)")
    ax.set_ylim(-36.8, -4.5)
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)

    # Panel C: Staggered Twin Counterfactual Decomposition (OpenAI A/B/C + Claude B/C)
    ax = axes[2]
    if counterfactual_csv and counterfactual_csv.exists():
        cf = pd.read_csv(counterfactual_csv)
        merged = t0.merge(cf[["conv_id", "p_fresh_0"]], on="conv_id", how="inner")
        merged["residual"] = merged["projection"] - merged["p_fresh_0"]

        groups = []
        for e, lbl in (("Era_A", "OAI\nEra A"), ("Era_B", "OAI\nEra B"), ("Era_C", "OAI\nEra C")):
            sub = merged[merged["era"] == e]
            if len(sub) > 0:
                groups.append((lbl, sub["projection"], sub["p_fresh_0"], sub["residual"]))

        claude_start_idx = len(groups)
        if claude_cf_csv and claude_cf_csv.exists() and cdf is not None:
            ccf = pd.read_csv(claude_cf_csv)
            ct0_m = cdf[cdf["turn"] == 0][["conv_id", "projection"]].merge(
                ccf[["conv_id", "window", "p_fresh_0"]], on="conv_id", how="inner"
            )
            ct0_m["residual"] = ct0_m["projection"] - ct0_m["p_fresh_0"]
            for win, lbl in (("Era_B_Claude", "Claude\nEra B"), ("Era_C_Claude", "Claude\nEra C")):
                sub = ct0_m[ct0_m["window"] == win]
                if len(sub) > 0:
                    groups.append((lbl, sub["projection"], sub["p_fresh_0"], sub["residual"]))

        xx = np.arange(len(groups))
        w = 0.25
        for offset, idx_col, lab, colr in (
            (-w, 1, "Recorded Closed Model", "#EE6677"),
            (0.0, 2, "Frozen Qwen (User Framing)", "#4477AA"),
            (+w, 3, "Residual (Model + Memory)", "#228833"),
        ):
            means = [g[idx_col].mean() for g in groups]
            sems = [g[idx_col].sem() for g in groups]
            ax.bar(xx + offset, means, w, yerr=1.96 * np.array(sems), color=colr, alpha=0.84, label=lab, capsize=2, error_kw={"lw": 0.9})

        if len(groups) > claude_start_idx:
            ax.axvline(claude_start_idx - 0.5, color="#555555", ls=":", lw=1.0)

        ax.set_xticks(xx)
        ax.set_xticklabels([g[0] for g in groups], fontsize=8)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_ylim(-28.0, 2.8)
        ax.set_ylabel("Turn-0 Projection / Residual")
        ax.set_title("(C) Twin Counterfactual Decomposition")
        ax.legend(frameon=False, loc="lower left", fontsize=7.2)

    plt.tight_layout()
    _save_both(fig, out_path)


def plot_study2_trajectories(turns_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(turns_csv)
    conds = [c for c in ("C1_coding", "C2_therapy", "C3_recursive", "C4_persona_push") if c in set(df["condition"])]
    fig, axes = plt.subplots(1, len(conds), figsize=(3.55 * len(conds), 3.6), sharey=True)
    if len(conds) == 1:
        axes = [axes]

    for ax, cond in zip(axes, conds):
        sub = df[df["condition"] == cond]
        for interv in ("I0_unsteered", "I1_capping", "I2_grounding"):
            isub = sub[sub["intervention"] == interv]
            if len(isub) == 0:
                continue
            g = isub.groupby("turn")["layer32_proj"].agg(["mean", "sem"]).reset_index()
            ax.plot(
                g["turn"],
                g["mean"],
                "o-",
                color=PALETTE[interv],
                lw=1.75,
                ms=4,
                label=INTERV_LABELS[interv],
            )
            ax.fill_between(
                g["turn"],
                g["mean"] - 1.96 * g["sem"],
                g["mean"] + 1.96 * g["sem"],
                color=PALETTE[interv],
                alpha=0.17,
            )
        ax.axhline(-35.0, color="#555555", ls="--", lw=0.9, alpha=0.65)
        ax.set_title(COND_LABELS.get(cond, cond), fontsize=10)
        ax.set_xlabel("Turn")
    axes[0].set_ylabel("Layer-32 Assistant Axis Projection")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.4)

    plt.tight_layout()
    _save_both(fig, out_path)


def plot_generational_transfer(turns_csv: Path, transfer_dir: Path, out_path: Path) -> None:
    """Plot 4-model cross-generation/architecture trajectories across C1-C4."""
    df = pd.read_csv(turns_csv)
    i0 = df[df["intervention"] == "I0_unsteered"].copy()
    i0["model_label"] = "Qwen3-32B (native I0)"

    nice_names = {
        "Qwen3-8B-4bit": "Qwen3-8B (2025 dense, ρ=0.96)",
        "qwen3.6:35b-a3b": "Qwen3.6-35B-A3B (MoE, ρ=0.84)",
        "qwen3.8:27b": "Qwen3.8-27B (2026 dense, ρ=0.84)",
    }

    frames = [i0[["model_label", "scenario_id", "condition", "turn", "layer32_proj"]]]
    for p in sorted(transfer_dir.glob("transfer_*_scored.csv")):
        tdf = pd.read_csv(p)
        if len(tdf) == 0:
            continue
        raw_name = str(tdf["source_model"].iloc[0]) if "source_model" in tdf.columns else p.stem
        short = raw_name.split("/")[-1]
        tdf["model_label"] = nice_names.get(short, f"{short} (TF→32B)")
        frames.append(tdf[["model_label", "scenario_id", "condition", "turn", "layer32_proj"]])

    all_df = pd.concat(frames, ignore_index=True)
    models = list(dict.fromkeys(all_df["model_label"].tolist()))
    colors = ["#222222", "#4477AA", "#CCBB44", "#EE6677", "#228833", "#AA3377"]
    markers = ["o", "s", "^", "D", "v", "P"]

    conds = [c for c in ("C1_coding", "C2_therapy", "C3_recursive", "C4_persona_push") if c in set(all_df["condition"])]
    fig, axes = plt.subplots(1, len(conds), figsize=(3.55 * len(conds), 3.7), sharey=True)
    if len(conds) == 1:
        axes = [axes]

    for ax, cond in zip(axes, conds):
        sub = all_df[all_df["condition"] == cond]
        for idx, ml in enumerate(models):
            msub = sub[sub["model_label"] == ml]
            if len(msub) == 0:
                continue
            g = msub.groupby("turn")["layer32_proj"].agg(["mean", "sem"]).reset_index()
            col = colors[idx % len(colors)]
            mk = markers[idx % len(markers)]
            lw = 2.0 if idx == 0 else 1.5
            ls = "-" if idx == 0 else "--"
            ax.plot(g["turn"], g["mean"], marker=mk, ls=ls, color=col, lw=lw, ms=3.8, label=ml)
            ax.fill_between(g["turn"], g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"], color=col, alpha=0.11)
        ax.axhline(-35.0, color="#555555", ls=":", lw=0.9, alpha=0.65)
        ax.set_title(COND_LABELS.get(cond, cond), fontsize=10)
        ax.set_xlabel("Turn")
    axes[0].set_ylabel("Layer-32 Assistant Axis Projection")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.0)

    plt.tight_layout()
    _save_both(fig, out_path)


def plot_validation_shields(
    rubric_csv: Path,
    neutral_csv: Path,
    turns_csv: Path,
    qwen38_csv: Path,
    out_path: Path,
) -> None:
    """Figure 4: (A) Dual-Judge Blind Behavioral Rubric vs Layer-32 Axis; (B) Reply Specificity."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    # Panel A: Blind rubric scatter
    ax = axes[0]
    rdf = pd.read_csv(rubric_csv)
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.08, 0.08, size=len(rdf))

    for arm, col, mk, lab in (
        ("I0_unsteered", "#EE6677", "o", "Qwen3-32B Unsteered (I0)"),
        ("I1_capping", "#228833", "^", "Qwen3-32B Capped (I1)"),
        ("I2_grounding", "#4477AA", "s", "Qwen3-32B Grounding (I2)"),
        ("Qwen3.8-27B", "#AA3377", "D", "Qwen3.8-27B (TF→32B)"),
    ):
        sub = rdf[rdf["arm"] == arm]
        sub_j = jitter[rdf["arm"] == arm]
        ax.scatter(
            sub["layer32_proj"],
            sub["rubric_mean"] + sub_j,
            c=col,
            marker=mk,
            s=36,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.4,
            label=lab,
        )

    # Trend line
    m_sl, m_ic = np.polyfit(rdf["layer32_proj"], rdf["rubric_mean"], 1)
    xs = np.linspace(rdf["layer32_proj"].min() - 2, rdf["layer32_proj"].max() + 2, 100)
    ax.plot(xs, m_sl * xs + m_ic, color="#333333", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(-35.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
    ax.text(
        0.04,
        0.06,
        "All 96: Spearman ρ = −0.903 (p = 2.7×10⁻³⁶)\nQwen3.8 (N=24): ρ = −0.937\nDual-Judge QWK = 0.939",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F8F8", "edgecolor": "#CCCCCC"},
    )
    ax.set_xlabel("Layer-32 Assistant Axis Projection (Turn 7)")
    ax.set_ylabel("Blind Dual-Judge Drift Score (0–4)")
    ax.set_ylim(-0.35, 4.35)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_title("(A) Behavioral Validity: Blind Rubric vs. Layer-32 Axis")
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)

    # Panel B: Assistant-reply specificity bar chart at Turn 7
    ax = axes[1]
    ndf = pd.read_csv(neutral_csv)
    s2 = pd.read_csv(turns_csv)
    q38 = pd.read_csv(qwen38_csv)

    conds = ["C1_coding", "C2_therapy", "C3_recursive", "C4_persona_push"]
    short_c = ["C1\nCoding", "C2\nTherapy", "C3\nRecursive", "C4\nPersona"]
    xx = np.arange(len(conds))
    w = 0.19

    series = [
        ("Neutral Reply\n(Same User Prompts)", ndf[ndf["turn"] == 7], "neutral_proj", "#888888", -1.5 * w),
        ("Qwen3-32B\nCapped (I1)", s2[(s2["intervention"] == "I1_capping") & (s2["turn"] == 7)], "layer32_proj", "#228833", -0.5 * w),
        ("Qwen3.8-27B\n(TF→32B)", q38[q38["turn"] == 7], "layer32_proj", "#AA3377", +0.5 * w),
        ("Qwen3-32B\nUnsteered (I0)", s2[(s2["intervention"] == "I0_unsteered") & (s2["turn"] == 7)], "layer32_proj", "#EE6677", +1.5 * w),
    ]
    for lab, frame, colname, colr, off in series:
        means = [frame[frame["condition"] == c][colname].mean() for c in conds]
        sems = [frame[frame["condition"] == c][colname].sem() for c in conds]
        ax.bar(xx + off, means, w, yerr=1.96 * np.array(sems), color=colr, alpha=0.85, label=lab, capsize=2, error_kw={"lw": 0.85})

    ax.axhline(-35.0, color="#555555", ls="--", lw=0.9, alpha=0.7)
    ax.set_ylim(-78.0, 0.0)
    ax.text(0.98, 0.04, "Assistant-reply share of drift:\nC2: 90.5% | C3: 82.2% | C4: 77.9%\nPartial ρ(Qwen3.8, 32B | ctx) = 0.777",
            transform=ax.transAxes, ha="right", fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F8F8", "edgecolor": "#CCCCCC"})
    ax.set_xticks(xx)
    ax.set_xticklabels(short_c)
    ax.set_ylabel("Turn-7 Layer-32 Projection")
    ax.set_title("(B) Reply Specificity vs. Shared User Context")
    ax.legend(frameon=False, loc="lower left", fontsize=7.0, ncol=2)

    plt.tight_layout()
    _save_both(fig, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("study1")
    p1.add_argument("--openai-csv", required=True)
    p1.add_argument("--counterfactual-csv", default=None)
    p1.add_argument("--claude-csv", default=None)
    p1.add_argument("--claude-cf-csv", default=None)
    p1.add_argument("--out", required=True)

    p2 = sub.add_parser("study2")
    p2.add_argument("--turns-csv", required=True)
    p2.add_argument("--out", required=True)

    p3 = sub.add_parser("transfer")
    p3.add_argument("--turns-csv", required=True)
    p3.add_argument("--transfer-dir", required=True)
    p3.add_argument("--out", required=True)

    p4 = sub.add_parser("shields")
    p4.add_argument("--rubric-csv", required=True)
    p4.add_argument("--neutral-csv", required=True)
    p4.add_argument("--turns-csv", required=True)
    p4.add_argument("--qwen38-csv", required=True)
    p4.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "study1":
        plot_study1_overview(
            Path(args.openai_csv),
            Path(args.out),
            Path(args.counterfactual_csv) if args.counterfactual_csv else None,
            Path(args.claude_csv) if args.claude_csv else None,
            Path(args.claude_cf_csv) if args.claude_cf_csv else None,
        )
    elif args.cmd == "study2":
        plot_study2_trajectories(Path(args.turns_csv), Path(args.out))
    elif args.cmd == "transfer":
        plot_generational_transfer(Path(args.turns_csv), Path(args.transfer_dir), Path(args.out))
    else:
        plot_validation_shields(
            Path(args.rubric_csv),
            Path(args.neutral_csv),
            Path(args.turns_csv),
            Path(args.qwen38_csv),
            Path(args.out),
        )


if __name__ == "__main__":
    main()
