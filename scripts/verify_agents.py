"""
Step 9: verification report for the LLM agent runs, and the repeatability check.

For each agent run it counts:
  - invalid replies (not usable JSON) and fallbacks to the conformal upper bound
  - decisions outside the uncertainty range shown in the prompt (in GPUs)
  - decisions that changed by more than 50% from the previous hour
  - stickiness: the share of decisions equal to the agent's own previous
    decision (each pool's first hour has none and is left out), next to how
    often the GPUs needed stayed the same from one hour to the next
  - reasons that mention information the prompt didn't give: numbers that
    aren't in the prompt (or the decision itself), or words like "weekend".
    This is a rough flag for a human to read, nothing is changed.
It also re-checks the lead-time rule from the logs themselves.

Repeatability: the no-learning agent was run a second time on the first 24
test hours of two pools (results/agent_log_repeat.csv). This reports the share
of decisions identical to the first run.

Run from the project root (after the agent runs):
    python scripts/verify_agents.py

Outputs:
    results/agent_verification.csv
    results/agent_flagged_reasons.csv   every flagged reason or lesson, for reading
    results/agent_repeatability.csv
"""

import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.common import ROOT, load_config, load_pools

RUNS = [
    ("llm_agent", 1, "results/agent_log_nolearn.csv"),
    ("llm_agent_learning", 1, "results/agent_log_learning.csv"),
    ("llm_agent_learning", 2, "results/agent_log_learning_lead2.csv"),
    ("llm_agent_learning", 3, "results/agent_log_learning_lead3.csv"),
]

# Things the prompt never mentions; if a reason relies on them it's making something up
OUTSIDE_WORDS = ["weekend", "weekday", "holiday", "yesterday", "tomorrow", "week", "month", "latency",
                 "cpu", "temperature", "news", "event"]
SYSTEM_NUMBERS = {"5"}  # "5 times worse" is in the system message


def numbers_in(text):
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+", str(text))}


def unsupported(text, allowed_numbers):
    """Return what in the text isn't backed by the prompt (empty string if nothing)."""
    text = "" if pd.isna(text) else str(text)
    extra_numbers = sorted(numbers_in(text) - allowed_numbers, key=int)
    words = [w for w in OUTSIDE_WORDS if re.search(rf"\b{w}\b", text, flags=re.IGNORECASE)]
    return ", ".join([f"number {n}" for n in extra_numbers] + [f"word '{w}'" for w in words])


def verify_run(method, lead, log, reflections, cfg, pools):
    log = log.sort_values(["pool", "target_hour"]).reset_index(drop=True)
    flagged = []

    for r in log.itertuples(index=False):
        allowed = numbers_in(r.prompt) | numbers_in(r.gpus) | SYSTEM_NUMBERS
        if pd.notna(r.llm_gpus):
            allowed |= numbers_in(int(r.llm_gpus))
        problem = unsupported(r.reason, allowed)
        if problem:
            flagged.append({"method": method, "lead": lead, "kind": "reason", "pool": r.pool,
                            "target_hour": r.target_hour, "text": r.reason, "not_in_prompt": problem})

    lessons_flagged = 0
    if reflections is not None:
        for r in reflections.itertuples(index=False):
            problem = unsupported(r.lesson, numbers_in(r.question) | SYSTEM_NUMBERS)
            if problem:
                lessons_flagged += 1
                flagged.append({"method": method, "lead": lead, "kind": "lesson", "pool": r.pool,
                                "target_hour": r.about_target, "text": r.lesson, "not_in_prompt": problem})

    previous = log.groupby("pool")["gpus"].shift(1)
    big_change = (log["gpus"] - previous).abs() > cfg["verification"]["big_change_threshold"] * previous

    # Stickiness, using the previous decision exactly as the prompt showed it
    shown_previous = pd.to_numeric(log["previous_decision"], errors="coerce")
    has_previous = shown_previous.notna()
    needed = pools.set_index(["pool", "hour"])["gpus_needed"]
    needed_now = needed.reindex(list(zip(log["pool"], log["target_hour"]))).to_numpy()
    needed_before = needed.reindex(list(zip(log["pool"], log["target_hour"] - 1))).to_numpy()

    # The lead-time rule, checked again from what was logged
    lead_ok = bool((log["latest_known_hour"] == log["target_hour"] - log["lead"]).all())
    if reflections is not None and len(reflections):
        lead_ok &= bool((reflections["made_at_hour"] >= reflections["about_target"]).all())

    row = {
        "method": method, "lead": lead, "decisions": len(log),
        "invalid_replies": int(log["invalid_replies"].sum()),
        "decisions_with_invalid_reply": int((log["invalid_replies"] > 0).sum()),
        "fallbacks": int(log["fallback"].sum()),
        "clipped_to_pool_limits": int(log["clipped"].sum()),
        "below_range_low": int((log["gpus"] < log["range_low"]).sum()),
        "above_range_high": int((log["gpus"] > log["range_high"]).sum()),
        "changed_over_50pct": int(big_change.sum()),
        "decisions_with_previous": int(has_previous.sum()),
        "share_same_as_previous_decision": (log["gpus"][has_previous] == shown_previous[has_previous]).mean(),
        "share_needed_same_as_previous_hour": (needed_now[has_previous] == needed_before[has_previous]).mean(),
        "reasons_flagged": sum(1 for f in flagged if f["kind"] == "reason"),
        "lessons": 0 if reflections is None else len(reflections),
        "lessons_flagged": lessons_flagged,
        "lead_time_rule_ok": lead_ok,
        "avg_seconds_per_decision": log["seconds"].mean(),
    }
    return row, flagged


def repeatability(cfg):
    first = pd.read_csv(ROOT / "results/agent_log_nolearn.csv")
    again = pd.read_csv(ROOT / "results/agent_log_repeat.csv")
    both = again.merge(first, on=["pool", "target_hour", "lead"], suffixes=("_again", "_first"), validate="one_to_one")

    rows = []
    for pool, g in list(both.groupby("pool")) + [("all", both)]:
        same = g["gpus_again"] == g["gpus_first"]
        rows.append({
            "pool": pool, "decisions": len(g), "identical_gpus": int(same.sum()), "share_identical": same.mean(),
            "identical_reply_text": int((g["raw_reply_again"] == g["raw_reply_first"]).sum()),
            "first_different_hour": None if same.all() else int(g.loc[~same, "target_hour"].min()),
        })
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    pools = load_pools(cfg)
    rows, flagged = [], []
    for method, lead, path in RUNS:
        log_path = ROOT / path
        if not log_path.exists():
            print(f"missing {path}, skipped")
            continue
        refl_path = log_path.with_name(log_path.name.replace("agent_log", "agent_reflections"))
        reflections = pd.read_csv(refl_path) if refl_path.exists() else None
        row, f = verify_run(method, lead, pd.read_csv(log_path), reflections, cfg, pools)
        rows.append(row)
        flagged += f

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results/agent_verification.csv", index=False)
    pd.DataFrame(flagged, columns=["method", "lead", "kind", "pool", "target_hour", "text", "not_in_prompt"]).to_csv(
        ROOT / "results/agent_flagged_reasons.csv", index=False)

    pd.set_option("display.width", 220)
    print("Verification (counts per run):")
    print(table.T.to_string(header=False))

    if (ROOT / "results/agent_log_repeat.csv").exists():
        rep = repeatability(cfg)
        rep.to_csv(ROOT / "results/agent_repeatability.csv", index=False)
        print("\nRepeatability (second run of llm_agent, first 24 test hours):")
        print(rep.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if not table["lead_time_rule_ok"].all():
        print("\nFAIL: a log breaks the lead-time rule")
        sys.exit(1)
    print("\nSaved results/agent_verification.csv, results/agent_flagged_reasons.csv, results/agent_repeatability.csv")


if __name__ == "__main__":
    main()
