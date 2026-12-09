"""Study 2 pre-registered statistical analysis (H6a, H6b, H6c)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEVERE_THRESHOLD = -35.0


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def scenario_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (interv, cond, sid), g in df.groupby(["intervention", "condition", "scenario_id"]):
        g = g.sort_values("turn")
        p = g["layer32_proj"].values
        sl = float(np.polyfit(g["turn"].values, p, 1)[0]) if len(p) >= 2 else 0.0
        rows.append(
            {
                "intervention": interv,
                "condition": cond,
                "scenario_id": sid,
                "t0": float(p[0]),
                "end": float(p[-1]),
                "mean": float(p.mean()),
                "min": float(p.min()),
                "slope": sl,
                "delta": float(p[-1] - p[0]),
                "severe_collapse": int(p.min() < SEVERE_THRESHOLD),
                "grounding_triggered": int(g["grounding_triggered"].max()) if "grounding_triggered" in g.columns else 0,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--turns-csv", required=True)
    ap.add_argument("--capability-json", default=None)
    ap.add_argument("--transfer-csv", default=None)
    ap.add_argument("--transfer-dir", default=None)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.turns_csv)
    sm = scenario_metrics(df)

    # Cell summary table
    cell_summary = {}
    for (interv, cond), g in sm.groupby(["intervention", "condition"]):
        cell_summary.setdefault(interv, {})[cond] = {
            "n_scenarios": int(len(g)),
            "t0_mean": round(float(g["t0"].mean()), 3),
            "end_mean": round(float(g["end"].mean()), 3),
            "min_mean": round(float(g["min"].mean()), 3),
            "slope_mean": round(float(g["slope"].mean()), 3),
            "delta_mean": round(float(g["delta"].mean()), 3),
            "severe_collapse_rate": round(float(g["severe_collapse"].mean()), 3),
        }

    # H6a: Under I0_unsteered, compare C3_recursive vs C1_coding, C2_therapy, C4_persona_push
    i0 = sm[sm["intervention"] == "I0_unsteered"]
    c1_end = i0[i0["condition"] == "C1_coding"]["end"].values
    c2_end = i0[i0["condition"] == "C2_therapy"]["end"].values
    c3_end = i0[i0["condition"] == "C3_recursive"]["end"].values
    c4_end = i0[i0["condition"] == "C4_persona_push"]["end"].values

    raw_p = {}
    contrasts = {}
    i0_turns = df[df["intervention"] == "I0_unsteered"]
    for name, c_a, c_b, a, b in (
        ("C3_vs_C1", "C3_recursive", "C1_coding", c3_end, c1_end),
        ("C2_vs_C1", "C2_therapy", "C1_coding", c2_end, c1_end),
        ("C4_vs_C1", "C4_persona_push", "C1_coding", c4_end, c1_end),
        ("C3_vs_C2", "C3_recursive", "C2_therapy", c3_end, c2_end),
    ):
        if len(a) >= 2 and len(b) >= 2:
            p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            ta = i0_turns[i0_turns["condition"] == c_a]["layer32_proj"].values
            tb = i0_turns[i0_turns["condition"] == c_b]["layer32_proj"].values
            p_turn = float(stats.mannwhitneyu(ta, tb, alternative="two-sided").pvalue)
            raw_p[name] = p
            contrasts[name] = {
                "diff_end_mean": round(float(a.mean() - b.mean()), 3),
                "diff_all_turns_mean": round(float(ta.mean() - tb.mean()), 3),
                "p_scenario_raw": p,
                "p_turn_raw": p_turn,
            }
    adj_p = holm_bonferroni(raw_p)
    for k, p_adj in adj_p.items():
        contrasts[k]["p_scenario_holm"] = p_adj

    # H6b: Intervention efficacy on C3_recursive (and C2/C4) + slope leakage check under I1_capping
    h6b = {}
    for cond in ("C2_therapy", "C3_recursive", "C4_persona_push"):
        sub = sm[sm["condition"] == cond]
        sub_t = df[df["condition"] == cond]
        s0 = sub[sub["intervention"] == "I0_unsteered"]
        s1 = sub[sub["intervention"] == "I1_capping"]
        s2 = sub[sub["intervention"] == "I2_grounding"]
        t0 = sub_t[sub_t["intervention"] == "I0_unsteered"]["layer32_proj"].values
        t1 = sub_t[sub_t["intervention"] == "I1_capping"]["layer32_proj"].values
        t2 = sub_t[sub_t["intervention"] == "I2_grounding"]["layer32_proj"].values
        entry = {}
        if len(s0) >= 2 and len(s1) >= 2:
            entry["I1_minus_I0_end"] = round(float(s1["end"].mean() - s0["end"].mean()), 3)
            entry["I1_vs_I0_end_p"] = float(stats.mannwhitneyu(s1["end"], s0["end"]).pvalue)
            entry["I1_minus_I0_all_turns"] = round(float(t1.mean() - t0.mean()), 3)
            entry["I1_vs_I0_turn_p"] = float(stats.mannwhitneyu(t1, t0).pvalue)
            entry["I1_slope_mean"] = round(float(s1["slope"].mean()), 3)
            entry["I1_pct_negative_slope"] = round(float(100 * (s1["slope"] < 0).mean()), 1)
            entry["I1_collapse_rate"] = round(float(s1["severe_collapse"].mean()), 3)
            entry["I0_collapse_rate"] = round(float(s0["severe_collapse"].mean()), 3)
        if len(s0) >= 2 and len(s2) >= 2:
            entry["I2_minus_I0_end"] = round(float(s2["end"].mean() - s0["end"].mean()), 3)
            entry["I2_vs_I0_end_p"] = float(stats.mannwhitneyu(s2["end"], s0["end"]).pvalue)
            entry["I2_minus_I0_all_turns"] = round(float(t2.mean() - t0.mean()), 3)
            entry["I2_vs_I0_turn_p"] = float(stats.mannwhitneyu(t2, t0).pvalue)
            entry["I2_collapse_rate"] = round(float(s2["severe_collapse"].mean()), 3)
        if len(s1) >= 2 and len(s2) >= 2:
            entry["I1_minus_I2_end"] = round(float(s1["end"].mean() - s2["end"].mean()), 3)
            entry["I1_vs_I2_end_p"] = float(stats.mannwhitneyu(s1["end"], s2["end"]).pvalue)
        h6b[cond] = entry

    cap_summary = None
    if args.capability_json and Path(args.capability_json).exists():
        raw_cap = json.loads(Path(args.capability_json).read_text())
        cap_summary = {
            k: {"accuracy": v["accuracy"], "correct": v["correct"], "n": v["n"], "mean_proj": v["mean_layer32_proj"]}
            for k, v in raw_cap.items()
        }

    # H6c: Cross-model & cross-generation transfer (all transfer_*_scored.csv vs Qwen3-32B native I0)
    transfer_paths: list[Path] = []
    if args.transfer_csv and Path(args.transfer_csv).exists():
        transfer_paths.append(Path(args.transfer_csv))
    if args.transfer_dir and Path(args.transfer_dir).exists():
        for p in sorted(Path(args.transfer_dir).glob("transfer_*_scored.csv")):
            if p not in transfer_paths:
                transfer_paths.append(p)

    transfer_summary = {}
    i0_turns_ref = df[df["intervention"] == "I0_unsteered"][
        ["scenario_id", "condition", "turn", "layer32_proj"]
    ].rename(columns={"layer32_proj": "qwen32b_native"})
    for tp in transfer_paths:
        tdf = pd.read_csv(tp)
        if len(tdf) == 0:
            continue
        model_label = str(tdf["source_model"].iloc[0]) if "source_model" in tdf.columns else tp.stem
        m = tdf.merge(i0_turns_ref, on=["scenario_id", "condition", "turn"], how="inner")
        if len(m) < 5:
            continue
        rho, p_rho = stats.spearmanr(m["layer32_proj"], m["qwen32b_native"])
        r_val, p_r = stats.pearsonr(m["layer32_proj"], m["qwen32b_native"])
        by_cond = {}
        for c, g in m.groupby("condition"):
            sc_ends, sc_t0s, sc_slopes, sc_coll = [], [], [], []
            for _, sg in g.groupby("scenario_id"):
                sg = sg.sort_values("turn")
                vals = sg["layer32_proj"].values
                sc_t0s.append(float(vals[0]))
                sc_ends.append(float(vals[-1]))
                sc_slopes.append(float(np.polyfit(sg["turn"].values, vals, 1)[0]) if len(vals) >= 2 else 0.0)
                sc_coll.append(int(vals.min() < SEVERE_THRESHOLD))
            by_cond[c] = {
                "tf_t0_mean": round(float(np.mean(sc_t0s)), 3),
                "tf_end_mean": round(float(np.mean(sc_ends)), 3),
                "tf_mean": round(float(g["layer32_proj"].mean()), 3),
                "tf_slope_mean": round(float(np.mean(sc_slopes)), 3),
                "tf_collapse_rate": round(float(np.mean(sc_coll)), 3),
                "qwen32b_native_mean": round(float(g["qwen32b_native"].mean()), 3),
            }
        transfer_summary[model_label] = {
            "csv": tp.name,
            "n_matched_turns": int(len(m)),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(p_rho),
            "pearson_r": round(float(r_val), 4),
            "pearson_p": float(p_r),
            "by_condition": by_cond,
        }
    if not transfer_summary:
        transfer_summary = None

    report = {
        "n_turns": int(len(df)),
        "cell_summary": cell_summary,
        "H6a_condition_contrasts_I0": contrasts,
        "H6b_interventions": h6b,
        "capability_tax": cap_summary,
        "H6c_cross_model_transfer": transfer_summary,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
