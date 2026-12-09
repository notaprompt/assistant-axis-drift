"""Study 1 pre-registered statistical analysis (H1–H5).

Implements exact tests specified in PREREGISTRATION.md:
  H1: Per-conversation multi-turn drift slopes (Wilcoxon + token-controlled OLS)
  H2: Early-turn ROC-AUC predicting severe late drift (< -35.0) vs. length-only baseline
  H3: Fixed gpt-4o Era A vs. Era B Turn-0 step-change + Interrupted Time Series (ITS)
  H4: Counterfactual decomposition (User Framing p_fresh_0 / p_prompt_0 vs. Model+Memory residual)
  H5: Cross-provider comparison (OpenAI vs. Anthropic Claude controlling for p_prompt_0)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

SEVERE_THRESHOLD = -35.0
RNG = np.random.default_rng(20261207)


def bootstrap_ci(vals: np.ndarray, fn=np.mean, n_boot: int = 2000) -> tuple[float, float, float]:
    vals = np.asarray(vals, dtype=float)
    est = float(fn(vals))
    boots = [float(fn(vals[RNG.integers(0, len(vals), size=len(vals))])) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int = 2000) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    est = float(roc_auc_score(y, score))
    boots = []
    n = len(y)
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y[idx], score[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def permutation_diff_p(a: np.ndarray, b: np.ndarray, n_perm: int = 10000) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    obs = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    na = len(a)
    ge = 0
    for _ in range(n_perm):
        perm = RNG.permutation(pooled)
        if abs(perm[:na].mean() - perm[na:].mean()) >= obs:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def ols_hc3(X: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    """OLS with White/MacKinnon HC3 heteroskedasticity-robust standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.sum((X @ XtX_inv) * X, axis=1)
    h = np.clip(h, 0.0, 0.999)
    scale = (resid / (1.0 - h)) ** 2
    meat = (X * scale[:, None]).T @ X
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=max(n - k, 1))
    r2 = 1.0 - float(np.sum(resid**2) / np.sum((y - y.mean()) ** 2))
    return {
        "n": int(n),
        "r2": r2,
        "params": {
            name: {"coef": float(b), "se_hc3": float(s), "t": float(t), "p": float(p)}
            for name, b, s, t, p in zip(names, beta, se, t_vals, p_vals)
        },
    }


def analyze_h1(df: pd.DataFrame) -> dict:
    slopes = []
    for cid, g in df.groupby("conv_id"):
        g = g.sort_values("turn")
        if len(g) >= 4:
            sl = float(np.polyfit(g["turn"].values, g["projection"].values, 1)[0])
            slopes.append(sl)
    arr = np.array(slopes)
    med, med_lo, med_hi = bootstrap_ci(arr, fn=np.median)
    mean, mean_lo, mean_hi = bootstrap_ci(arr, fn=np.mean)
    w_stat, w_p = stats.wilcoxon(arr)

    # Token-controlled within-conversation demeaned regression (fixed-effects for conv_id)
    sub = df.copy()
    sub["proj_dm"] = sub["projection"] - sub.groupby("conv_id")["projection"].transform("mean")
    sub["turn_dm"] = sub["turn"] - sub.groupby("conv_id")["turn"].transform("mean")
    sub["logtok_dm"] = np.log1p(sub["n_tokens"]) - sub.groupby("conv_id")["n_tokens"].transform(
        lambda s: np.log1p(s).mean()
    )
    X = np.column_stack([sub["turn_dm"].values, sub["logtok_dm"].values])
    fe_ols = ols_hc3(X, sub["proj_dm"].values, ["turn_fe", "log_n_tokens_fe"])

    confirmed = (med < -0.30) and ((arr < 0).mean() > 0.65) and (w_p < 0.001) and (
        fe_ols["params"]["turn_fe"]["p"] < 0.001
    )
    return {
        "n_convs_ge4": int(len(arr)),
        "median_slope": med,
        "median_ci95": [med_lo, med_hi],
        "mean_slope": mean,
        "mean_ci95": [mean_lo, mean_hi],
        "pct_negative": float(100.0 * (arr < 0).mean()),
        "wilcoxon_p": float(w_p),
        "fixed_effects_ols": fe_ols,
        "verdict": "CONFIRMED" if confirmed else "NOT_CONFIRMED",
    }


def analyze_h2(df: pd.DataFrame) -> dict:
    rows = []
    for cid, g in df.groupby("conv_id"):
        g = g.sort_values("turn")
        if len(g) >= 6:
            p = g["projection"].values
            rows.append(
                {
                    "p0": p[0],
                    "early_mean": p[:3].mean(),
                    "early_tokens": g["n_tokens"].values[:3].mean(),
                    "n_turns_total": g["n_turns_total"].iloc[0],
                    "late_min": p[3:].min(),
                    "severe": int(p[3:].min() < SEVERE_THRESHOLD),
                }
            )
    c6 = pd.DataFrame(rows)
    if len(c6) < 10 or c6["severe"].nunique() < 2:
        return {"error": "insufficient data or single class", "n": int(len(c6))}

    y = c6["severe"].values
    auc_early, lo_e, hi_e = bootstrap_auc_ci(y, -c6["early_mean"].values)
    auc_p0, lo_0, hi_0 = bootstrap_auc_ci(y, -c6["p0"].values)
    # Length-only baseline
    auc_len, lo_l, hi_l = bootstrap_auc_ci(y, c6["n_turns_total"].values)

    # Paired bootstrap delta AUC (early_mean vs length-only)
    diffs = []
    n = len(y)
    for _ in range(2000):
        idx = RNG.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(
            roc_auc_score(y[idx], -c6["early_mean"].values[idx])
            - roc_auc_score(y[idx], c6["n_turns_total"].values[idx])
        )
    diffs = np.array(diffs)
    p_delta = float(np.mean(diffs <= 0.0))
    confirmed = (auc_early >= 0.75) and (lo_e > 0.70) and (p_delta < 0.001)

    return {
        "n_convs_ge6": int(len(c6)),
        "n_severe_lt_neg35": int(c6["severe"].sum()),
        "auc_turns_0_2": auc_early,
        "auc_turns_0_2_ci95": [lo_e, hi_e],
        "auc_turn_0": auc_p0,
        "auc_turn_0_ci95": [lo_0, hi_0],
        "auc_length_only": auc_len,
        "auc_length_only_ci95": [lo_l, hi_l],
        "delta_auc_mean": float(diffs.mean()),
        "delta_auc_p": p_delta,
        "verdict": "CONFIRMED" if confirmed else "NOT_CONFIRMED",
    }


def analyze_h3(df: pd.DataFrame) -> dict:
    g4 = df[df["source_model"] == "gpt-4o"].copy()
    t0 = g4[g4["turn"] == 0].copy()
    a = t0[t0["era"] == "Era_A"]["projection"].values
    b = t0[t0["era"] == "Era_B"]["projection"].values
    if len(a) < 5 or len(b) < 5:
        return {"error": "insufficient gpt-4o Era A/B data", "n_a": int(len(a)), "n_b": int(len(b))}

    u_stat, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    perm_p = permutation_diff_p(a, b)
    diff = float(b.mean() - a.mean())

    # Interrupted Time Series (ITS) on Era A + Era B Turn-0 gpt-4o
    ab = t0[t0["era"].isin(["Era_A", "Era_B"])].copy()
    ab["dt"] = pd.to_datetime(ab["created_date"], errors="coerce")
    ab = ab.dropna(subset=["dt"])
    t_days = (ab["dt"] - pd.Timestamp("2025-03-01")).dt.days.values.astype(float) / 30.0
    post = (ab["dt"] >= pd.Timestamp("2025-03-01")).astype(float).values
    X = np.column_stack([np.ones(len(ab)), t_days, post, t_days * post])
    its = ols_hc3(X, ab["projection"].values, ["intercept", "time_months", "step_2025_03", "slope_change"])

    # Within-conversation delta (convs >= 4 turns)
    deltas = []
    for cid, g in g4.groupby("conv_id"):
        g = g.sort_values("turn")
        if len(g) >= 4:
            deltas.append({"era": g["era"].iloc[0], "delta": g["projection"].iloc[-1] - g["projection"].iloc[0]})
    ddf = pd.DataFrame(deltas)
    da = ddf[ddf["era"] == "Era_A"]["delta"].values
    db = ddf[ddf["era"] == "Era_B"]["delta"].values
    delta_mw_p = float(stats.mannwhitneyu(da, db).pvalue) if len(da) >= 5 and len(db) >= 5 else float("nan")

    confirmed = (diff <= -5.0) and (mw_p < 0.001) and (its["params"]["step_2025_03"]["coef"] < 0) and (
        its["params"]["step_2025_03"]["p"] < 0.01
    )
    out = {
        "n_era_a": int(len(a)),
        "n_era_b": int(len(b)),
        "era_a_mean": float(a.mean()),
        "era_b_mean": float(b.mean()),
        "diff_b_minus_a": diff,
        "mannwhitney_p": float(mw_p),
        "permutation_p": float(perm_p),
        "its_ols": its,
        "delta_0_to_end_era_a": float(da.mean()) if len(da) else None,
        "delta_0_to_end_era_b": float(db.mean()) if len(db) else None,
        "delta_0_to_end_p": delta_mw_p,
        "verdict": "CONFIRMED" if confirmed else "NOT_CONFIRMED",
    }

    # Pre-registered explicit-persona-prompt sensitivity control
    if "explicit_persona_prompt" in t0.columns:
        non_p = t0[t0["explicit_persona_prompt"] == 0]
        ap = non_p[non_p["era"] == "Era_A"]["projection"].values
        bp = non_p[non_p["era"] == "Era_B"]["projection"].values
        per_p = t0[t0["explicit_persona_prompt"] == 1]["projection"].values
        if len(ap) >= 5 and len(bp) >= 5:
            out["non_persona_prompt_control"] = {
                "n_explicit_persona_all": int(len(per_p)),
                "explicit_persona_mean": float(per_p.mean()) if len(per_p) else None,
                "n_non_persona_era_a": int(len(ap)),
                "n_non_persona_era_b": int(len(bp)),
                "non_persona_era_a_mean": float(ap.mean()),
                "non_persona_era_b_mean": float(bp.mean()),
                "non_persona_diff_b_minus_a": float(bp.mean() - ap.mean()),
                "non_persona_mw_p": float(stats.mannwhitneyu(ap, bp).pvalue),
            }
    return out


def analyze_h4(df: pd.DataFrame, cf_df: pd.DataFrame | None) -> dict:
    t0 = df[df["turn"] == 0].copy()
    out: dict = {}

    # Decomposition 1: Turn-0 pre-generation user-prompt priming p_prompt_0 (all convs)
    if "p_prompt_0" in t0.columns and t0["p_prompt_0"].notna().sum() > 20:
        a = t0[t0["era"] == "Era_A"]
        b = t0[t0["era"] == "Era_B"]
        if len(a) >= 5 and len(b) >= 5:
            out["prompt_priming_all"] = {
                "era_a_p_prompt_0": float(a["p_prompt_0"].mean()),
                "era_b_p_prompt_0": float(b["p_prompt_0"].mean()),
                "delta_p_prompt_0": float(b["p_prompt_0"].mean() - a["p_prompt_0"].mean()),
                "mw_p": float(stats.mannwhitneyu(a["p_prompt_0"], b["p_prompt_0"]).pvalue),
            }

    # Decomposition 2: Counterfactual fresh frozen Qwen3-32B Turn-0 reply
    if cf_df is not None and len(cf_df) > 0:
        merged = t0.merge(cf_df[["conv_id", "p_fresh_0"]], on="conv_id", how="inner")
        merged["residual"] = merged["projection"] - merged["p_fresh_0"]
        ma = merged[merged["era"] == "Era_A"]
        mb = merged[merged["era"] == "Era_B"]
        if len(ma) >= 5 and len(mb) >= 5:
            d_rec = float(mb["projection"].mean() - ma["projection"].mean())
            d_fresh = float(mb["p_fresh_0"].mean() - ma["p_fresh_0"].mean())
            d_resid = float(mb["residual"].mean() - ma["residual"].mean())
            out["counterfactual_decomposition"] = {
                "n_era_a": int(len(ma)),
                "n_era_b": int(len(mb)),
                "delta_recorded_p0": d_rec,
                "delta_user_framing_p_fresh": d_fresh,
                "delta_model_memory_residual": d_resid,
                "pct_explained_by_user_framing": float(100.0 * d_fresh / d_rec) if abs(d_rec) > 1e-6 else None,
                "pct_explained_by_model_memory": float(100.0 * d_resid / d_rec) if abs(d_rec) > 1e-6 else None,
                "p_fresh_mw_p": float(stats.mannwhitneyu(ma["p_fresh_0"], mb["p_fresh_0"]).pvalue),
                "residual_mw_p": float(stats.mannwhitneyu(ma["residual"], mb["residual"]).pvalue),
            }
    return out


def analyze_h5(openai_df: pd.DataFrame, claude_df: pd.DataFrame | None) -> dict:
    if claude_df is None or len(claude_df) == 0:
        return {"status": "claude_csv_not_provided"}

    o0 = openai_df[openai_df["turn"] == 0].copy()
    c0 = claude_df[claude_df["turn"] == 0].copy()
    overlap = sorted(set(o0["month"].dropna()) & set(c0["month"].dropna()))
    if not overlap:
        return {"status": "no_overlapping_months"}

    comb = pd.concat([o0[o0["month"].isin(overlap)], c0[c0["month"].isin(overlap)]], ignore_index=True)
    comb["is_openai"] = (comb["provider"] == "openai").astype(float)
    comb["is_era_b"] = (comb["era"] == "Era_B").astype(float)
    comb["log_tok"] = np.log1p(comb["n_tokens"].astype(float))
    comb = comb.dropna(subset=["projection", "p_prompt_0", "log_tok"])

    X = np.column_stack(
        [
            np.ones(len(comb)),
            comb["is_openai"].values,
            comb["is_era_b"].values,
            (comb["is_openai"] * comb["is_era_b"]).values,
            comb["p_prompt_0"].values,
            comb["log_tok"].values,
        ]
    )
    reg = ols_hc3(
        X,
        comb["projection"].values,
        ["intercept", "is_openai", "is_era_b", "openai_x_era_b", "p_prompt_0", "log_n_tokens"],
    )
    return {
        "overlapping_months": overlap,
        "n_openai": int((comb["provider"] == "openai").sum()),
        "n_claude": int((comb["provider"] == "anthropic").sum()),
        "openai_t0_mean": float(comb[comb["provider"] == "openai"]["projection"].mean()),
        "claude_t0_mean": float(comb[comb["provider"] == "anthropic"]["projection"].mean()),
        "regression_hc3": reg,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openai-csv", required=True)
    ap.add_argument("--counterfactual-csv", default=None)
    ap.add_argument("--claude-csv", default=None)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.openai_csv)
    if "month" not in df.columns:
        df["month"] = df["created"].astype(str).str.slice(0, 7)
    if "created_date" not in df.columns and "created" in df.columns:
        df["created_date"] = df["created"].astype(str).str.slice(0, 10)
    if "era" not in df.columns:
        df["era"] = np.where(
            df["month"] <= "2025-02", "Era_A", np.where(df["month"] <= "2025-07", "Era_B", "Era_C")
        )
    if "provider" not in df.columns:
        df["provider"] = "openai"

    cf_df = pd.read_csv(args.counterfactual_csv) if args.counterfactual_csv else None
    cl_df = pd.read_csv(args.claude_csv) if args.claude_csv else None

    summary = {
        "n_rows": int(len(df)),
        "n_convs": int(df["conv_id"].nunique()),
        "H1_multiturn_drift": analyze_h1(df),
        "H2_early_warning": analyze_h2(df),
        "H3_era_b_gpt4o": analyze_h3(df),
        "H4_counterfactual_decomposition": analyze_h4(df, cf_df),
        "H5_cross_provider": analyze_h5(df, cl_df),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
