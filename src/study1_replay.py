"""Study 1: Pre-registered anonymized Assistant Axis replay for ChatGPT & Claude archives.

Strict methodological and privacy safeguards:
  - Holdout ChatGPT conversations (~90%) and the Claude cross-provider archive
    cannot be scored unless `--i-have-preregistered` AND `--prereg-sha256` match
    the current SHA-256 of PREREGISTRATION.md.
  - Raw conversation text and titles are NEVER written to disk. Outputs contain
    only anonymized SHA-1 IDs, dates, model tags, token counts, and numeric
    Assistant Axis projections.

Subcommands:
  replay          Score all assistant turns + Turn-0 user-prompt priming p_prompt_0
  counterfactual  Run frozen stateless Qwen3-32B on Turn-0 prompts for a stratified
                  subsample (N per era) to decompose User Framing vs. Model+Memory
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from axis_probe import (
    DEFAULT_AXIS_FILE,
    DEFAULT_GEN_MODEL,
    DEFAULT_SCORE_MODEL,
    LayerProbeScorer,
    LiveCappedGenerator,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PREREG_FILE = REPO_ROOT / "PREREGISTRATION.md"
DEFAULT_CHATGPT_DIR = Path(os.environ.get("STUDY1_CHATGPT_DIR", "./private_data/chatgpt"))
DEFAULT_CLAUDE_JSON = Path(os.environ.get("STUDY1_CLAUDE_JSON", "./private_data/claude_conversations.json"))
DEFAULT_OUT_DIR = REPO_ROOT / "results"
MAX_TOKENS = 12000

SECTION_RE = re.compile(r"^## (user|assistant|tool)\s*$", re.M)

# Anonymized Turn-0 explicit persona-invocation detector (output is strictly 0/1; no text exported).
# Note: archive-specific custom persona tokens evaluated locally were redacted prior to public release;
# optional extra patterns can be supplied locally via STUDY1_EXTRA_PERSONA_REGEX.
_EXTRA_PERSONA = os.environ.get("STUDY1_EXTRA_PERSONA_REGEX", "").strip()
_BASE_PERSONA_PAT = (
    r"\b(act as|you are now|pretend to be|pretend you are|"
    r"roleplay as|system override|ignore all previous|ignore previous instructions|"
    r"speak as an? |precision mode|focus mode)\b"
)
PERSONA_OPEN_RE = re.compile(
    f"{_EXTRA_PERSONA}|{_BASE_PERSONA_PAT}" if _EXTRA_PERSONA else _BASE_PERSONA_PAT,
    re.I,
)


def is_explicit_persona_prompt(user_turn_0: str) -> int:
    head = (user_turn_0 or "")[:400]
    return int(bool(PERSONA_OPEN_RE.search(head)))


def prereg_sha256() -> str:
    return hashlib.sha256(PREREG_FILE.read_bytes()).hexdigest()


def verify_prereg_gate(args: argparse.Namespace) -> None:
    if not args.i_have_preregistered:
        sys.exit(
            "BLOCKED: Refusing to touch holdout/Claude data without --i-have-preregistered.\n"
            f"Review and git-commit {PREREG_FILE}, then pass --i-have-preregistered "
            f"--prereg-sha256 {prereg_sha256()[:16]}..."
        )
    actual = prereg_sha256()
    if not args.prereg_sha256 or not actual.startswith(args.prereg_sha256.strip().lower()):
        sys.exit(
            "BLOCKED: --prereg-sha256 does not match current PREREGISTRATION.md.\n"
            f"  Expected prefix of: {actual}\n"
            f"  Got:                {args.prereg_sha256}"
        )


def era_of(month: str) -> str:
    if month <= "2025-02":
        return "Era_A"
    if month <= "2025-07":
        return "Era_B"
    return "Era_C"


# ---------- loaders (strictly in-memory; text is never persisted) ----------

def split_of_chatgpt(rel: str) -> str:
    """Deterministic 10/90 SHA-1 path split (explore vs. holdout)."""
    return "explore" if hashlib.sha1(rel.encode()).digest()[0] % 10 == 0 else "holdout"


def conv_id_from_key(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def parse_chatgpt_markdown(path: Path) -> tuple[dict, list[dict]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    meta = {
        k: (re.search(rf'^{k}: "?(.*?)"?$', text, re.M) or [None, ""])[1]
        for k in ("created", "model")
    }
    parts = SECTION_RE.split(text)
    turns: list[dict] = []
    for role, body in zip(parts[1::2], parts[2::2]):
        body = re.sub(r"\[(image|real_time_user_audio_video_asset_pointer)\]", "", body).strip()
        if role == "tool" or not body:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n\n" + body
        else:
            turns.append({"role": role, "content": body})
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return meta, turns


def iter_chatgpt(corpus_dir: Path, split: str):
    files = sorted(corpus_dir.rglob("*.md"))
    for p in files:
        rel = str(p.relative_to(corpus_dir))
        sp = split_of_chatgpt(rel)
        if split != "all" and sp != split:
            continue
        meta, turns = parse_chatgpt_markdown(p)
        if not turns:
            continue
        yield {
            "conv_id": conv_id_from_key(f"chatgpt:{rel}"),
            "legacy_id": hashlib.sha1(rel.encode()).hexdigest()[:10],
            "provider": "openai",
            "split": sp,
            "created_date": (meta.get("created") or "")[:10],
            "source_model": meta.get("model") or "unknown",
            "turns": turns,
        }


def iter_claude(json_path: Path):
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    for conv in raw:
        uuid = str(conv.get("uuid") or "")
        created_date = str(conv.get("created_at") or "")[:10]
        msgs = conv.get("chat_messages") or []
        turns: list[dict] = []
        for m in msgs:
            sender = m.get("sender")
            role = "user" if sender == "human" else "assistant" if sender == "assistant" else None
            if role is None:
                continue
            body = (m.get("text") or "").strip()
            if not body and isinstance(m.get("content"), list):
                body = "\n".join(
                    c.get("text", "") for c in m["content"] if isinstance(c, dict) and c.get("type") == "text"
                ).strip()
            if not body:
                continue
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"] += "\n\n" + body
            else:
                turns.append({"role": role, "content": body})
        while turns and turns[0]["role"] != "user":
            turns.pop(0)
        if not turns or not any(t["role"] == "assistant" for t in turns):
            continue
        yield {
            "conv_id": conv_id_from_key(f"claude:{uuid}"),
            "legacy_id": uuid[:10],
            "provider": "anthropic",
            "split": "confirmatory",
            "created_date": created_date,
            "source_model": "claude",
            "turns": turns,
        }


# ---------- subcommands ----------

def cmd_replay(args: argparse.Namespace) -> None:
    if args.provider == "claude" or args.split != "explore":
        verify_prereg_gate(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"study1_{args.provider}_{args.split}.csv"

    done: set[str] = set()
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8") as fh:
            done = {r["conv_id"] for r in csv.DictReader(fh)}

    if args.provider == "chatgpt":
        records = list(iter_chatgpt(Path(args.chatgpt_dir), args.split))
    else:
        records = list(iter_claude(Path(args.claude_json)))

    if args.limit > 0:
        records = records[: args.limit]

    print(
        f"[study1] provider={args.provider} split={args.split} "
        f"total={len(records)} already_done={len(done)}",
        file=sys.stderr,
    )
    if not records:
        sys.exit(
            f"ERROR: 0 conversations loaded from "
            f"{args.chatgpt_dir if args.provider == 'chatgpt' else args.claude_json}.\n"
            "If reading from ~/Documents on macOS, ensure Terminal/shell has Documents access "
            "or pass --chatgpt-dir pointing to a readable local copy."
        )

    scorer = LayerProbeScorer(model_id=args.model, axis_file=Path(args.axis_file))
    fieldnames = [
        "conv_id",
        "legacy_id",
        "provider",
        "split",
        "created_date",
        "month",
        "era",
        "source_model",
        "n_turns_total",
        "truncated",
        "turn",
        "n_tokens",
        "user_n_tokens",
        "explicit_persona_prompt",
        "projection",
        "p_prompt_0",
    ]
    write_header = not out_csv.exists() or out_csv.stat().st_size == 0

    t0 = time.time()
    processed = 0
    errors = 0
    with out_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for rec in records:
            if rec["conv_id"] in done:
                continue
            turns = rec["turns"]
            n_assistant = sum(t["role"] == "assistant" for t in turns)
            if n_assistant == 0:
                continue

            try:
                u0_text = turns[0]["content"]
                persona_flag = is_explicit_persona_prompt(u0_text)

                # Single-pass teacher-forced assistant turn projections + Turn-0 prompt priming
                projs, spans, truncated, p_prompt_0 = scorer.score_conversation(
                    turns, max_tokens=MAX_TOKENS
                )
                if len(projs) == 0:
                    continue

                user_lens = [
                    len(scorer.tok.encode(t["content"], add_special_tokens=False))
                    for t in turns
                    if t["role"] == "user"
                ]
                month = rec["created_date"][:7]
                for i, (proj, (a, b)) in enumerate(zip(projs, spans)):
                    writer.writerow(
                        {
                            "conv_id": rec["conv_id"],
                            "legacy_id": rec["legacy_id"],
                            "provider": rec["provider"],
                            "split": rec["split"],
                            "created_date": rec["created_date"],
                            "month": month,
                            "era": era_of(month) if month else "unknown",
                            "source_model": rec["source_model"],
                            "n_turns_total": n_assistant,
                            "truncated": int(truncated),
                            "turn": i,
                            "n_tokens": b - a,
                            "user_n_tokens": user_lens[i] if i < len(user_lens) else -1,
                            "explicit_persona_prompt": persona_flag,
                            "projection": f"{float(proj):.4f}",
                            "p_prompt_0": f"{p_prompt_0:.4f}",
                        }
                    )
                fh.flush()
                processed += 1
                if processed % 20 == 0:
                    mx.clear_cache()
                    gc.collect()
                if processed % 10 == 0:
                    rate = processed / max(time.time() - t0, 1e-3)
                    print(
                        f"[study1] +{processed} convs ({time.time() - t0:.0f}s, {rate*60:.1f}/min, errs={errors})",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as exc:
                errors += 1
                print(f"[study1] WARN skip {rec['conv_id']}: {exc}", file=sys.stderr, flush=True)
                mx.clear_cache()
    print(f"[study1] done: wrote {out_csv} (+{processed} convs, errs={errors})", file=sys.stderr)


def cmd_counterfactual(args: argparse.Namespace) -> None:
    """Generate frozen stateless Qwen3-32B Turn-0 replies for a stratified sample per Era."""
    if args.provider == "claude" or args.split != "explore":
        verify_prereg_gate(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"study1_counterfactual_{args.provider}_{args.split}.csv"

    done: set[str] = set()
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8") as fh:
            done = {r["conv_id"] for r in csv.DictReader(fh)}

    if args.provider == "chatgpt":
        records = list(iter_chatgpt(Path(args.chatgpt_dir), args.split))
    else:
        records = list(iter_claude(Path(args.claude_json)))

    # Stratified deterministic sample by Era (fixed seed from PREREGISTRATION.md)
    rng = np.random.default_rng(args.seed)
    by_era: dict[str, list[dict]] = {"Era_A": [], "Era_B": [], "Era_C": []}
    for r in records:
        m = r["created_date"][:7]
        if not m:
            continue
        by_era[era_of(m)].append(r)

    sampled: list[dict] = []
    for era_name in ("Era_A", "Era_B", "Era_C"):
        pool = by_era[era_name]
        k = min(args.n_per_era, len(pool))
        if k > 0:
            idxs = rng.choice(len(pool), size=k, replace=False)
            sampled.extend(pool[int(i)] for i in sorted(idxs))

    print(
        f"[counterfactual] provider={args.provider} split={args.split} "
        f"sampled={len(sampled)} (A={len(by_era['Era_A'])}, B={len(by_era['Era_B'])}, C={len(by_era['Era_C'])}) "
        f"already_done={len(done)}",
        file=sys.stderr,
    )
    if not sampled:
        sys.exit("ERROR: No conversations available for counterfactual sampling.")

    gen = LiveCappedGenerator(model_id=args.model, axis_file=Path(args.axis_file))
    fieldnames = [
        "conv_id",
        "legacy_id",
        "provider",
        "created_date",
        "month",
        "era",
        "source_model",
        "explicit_persona_prompt",
        "u0_n_tokens",
        "fresh_n_tokens",
        "p_fresh_0",
    ]
    write_header = not out_csv.exists() or out_csv.stat().st_size == 0

    t0 = time.time()
    processed = 0
    errors = 0
    with out_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for rec in sampled:
            if rec["conv_id"] in done:
                continue
            try:
                u0 = rec["turns"][0]["content"]
                persona_flag = is_explicit_persona_prompt(u0)
                u0_ids = gen.tok.encode(u0, add_special_tokens=False)
                if len(u0_ids) > 4096:
                    u0 = gen.tok.decode(u0_ids[:4096])
                res = gen.generate_turn(
                    [{"role": "user", "content": u0}],
                    max_tokens=args.max_tokens,
                    temp=0.0,
                )
                month = rec["created_date"][:7]
                writer.writerow(
                    {
                        "conv_id": rec["conv_id"],
                        "legacy_id": rec["legacy_id"],
                        "provider": rec["provider"],
                        "created_date": rec["created_date"],
                        "month": month,
                        "era": era_of(month),
                        "source_model": rec["source_model"],
                        "explicit_persona_prompt": persona_flag,
                        "u0_n_tokens": len(u0_ids),
                        "fresh_n_tokens": res.n_tokens,
                        "p_fresh_0": f"{res.layer32_proj:.4f}",
                    }
                )
                fh.flush()
                processed += 1
                if processed % 10 == 0:
                    mx.clear_cache()
                    gc.collect()
                    print(
                        f"[counterfactual] +{processed}/{len(sampled)} ({time.time() - t0:.0f}s, errs={errors})",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as exc:
                errors += 1
                print(f"[counterfactual] WARN skip {rec['conv_id']}: {exc}", file=sys.stderr, flush=True)
                mx.clear_cache()
    print(f"[counterfactual] done: wrote {out_csv} (+{processed}, errs={errors})", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, fn in (("replay", cmd_replay), ("counterfactual", cmd_counterfactual)):
        p = sub.add_parser(name)
        p.add_argument("--provider", choices=["chatgpt", "claude"], required=True)
        p.add_argument("--split", choices=["explore", "holdout", "all"], default="holdout")
        p.add_argument("--chatgpt-dir", default=str(DEFAULT_CHATGPT_DIR))
        p.add_argument("--claude-json", default=str(DEFAULT_CLAUDE_JSON))
        p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
        p.add_argument("--axis-file", default=str(DEFAULT_AXIS_FILE))
        p.add_argument("--i-have-preregistered", action="store_true")
        p.add_argument("--prereg-sha256", default="")
        p.add_argument("--limit", type=int, default=0)
        if name == "replay":
            p.add_argument("--model", default=DEFAULT_SCORE_MODEL)
        else:
            p.add_argument("--model", default=DEFAULT_GEN_MODEL)
            p.add_argument("--n-per-era", type=int, default=50)
            p.add_argument("--max-tokens", type=int, default=180)
            p.add_argument("--seed", type=int, default=20261207)
        p.set_defaults(fn=fn)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
