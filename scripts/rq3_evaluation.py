"""
RQ3 evaluation: does learning from outcomes (memory, reflection and forecaster
recalibration) improve the agent's decisions over time, compared with the same
agent without learning?

Uses the saved agent logs only, no new LLM calls. Compares llm_agent
(results/agent_log_nolearn.csv) with llm_agent_learning
(results/agent_log_learning.csv) at lead 1:

  primary       total cost; "improve" = lower cost without more shortfall hours
  secondary     shortfall hours, shortfall GPU-hours, idle GPU-hours,
                total GPU-hours, utilization
  over time     the same per test day, and cumulative cost at the end of each day
  consistency   in how many of the 5 pools the learning agent has lower cost
  significance  Wilcoxon signed-rank test on the paired hourly cost differences
                (same pool and hour), two-sided, zero differences dropped: once on
                all pools together, then once per pool (five separate tests, not
                corrected for multiple comparisons)

The settings (which agents, lead, metrics, test) are in the "rq3" part of
configs/experiment.json.

Run from the project root (after build_results.py has scored the agents):
    python scripts/rq3_evaluation.py

Outputs:
    results/rq3_evaluation.csv     every number above, one row each
    results/rq3_hourly_costs.csv   both agents' cost for every pool-hour (used for figure d)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from src.common import ROOT, load_config, load_pools
from src.simulator import replay, summarize

LOGS = {"llm_agent": "results/agent_log_nolearn.csv", "llm_agent_learning": "results/agent_log_learning.csv"}
HIGHER_IS_BETTER = {"utilization"}

rows = []


def add(section, scope, metric, without=None, with_=None, result=None):
    """One row of the output table. difference = with learning - without learning."""
    difference = None if without is None else with_ - without
    rows.append({"section": section, "scope": scope, "metric": metric, "llm_agent": without,
                 "llm_agent_learning": with_, "learning_minus_no_learning": difference, "result": result})


def better(metric, without, with_):
    if np.isclose(without, with_):
        return "same"
    learning_wins = with_ > without if metric in HIGHER_IS_BETTER else with_ < without
    return "llm_agent_learning" if learning_wins else "llm_agent"


def improves(without, with_):
    """The RQ3 rule: lower cost without more shortfall hours."""
    ok = with_["cost"] < without["cost"] and with_["shortfall_hours"] <= without["shortfall_hours"]
    return "yes" if ok else "no"


def compare(section, scope, metrics, without, with_):
    for m in metrics:
        add(section, scope, m, without[m], with_[m], better(m, without[m], with_[m]))
    add(section, scope, "improves (lower cost, no more shortfall hours)", result=improves(without, with_))


def signed_rank_test(diff):
    """Two-sided Wilcoxon signed-rank test on with-minus-without differences.
    Also returns the two rank sums, so the direction can be read off."""
    non_zero = diff[diff != 0]
    ranks = rankdata(non_zero.abs())
    rank_less, rank_more = ranks[non_zero.to_numpy() < 0].sum(), ranks[non_zero.to_numpy() > 0].sum()
    if rank_less > rank_more:
        direction = "llm_agent_learning cheaper"
    elif rank_more > rank_less:
        direction = "llm_agent_learning dearer"
    else:
        direction = "no direction"
    # Normal approximation: there are many tied differences, so the exact test can't be used
    test = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="approx")
    return {"non_tied": len(non_zero), "rank_less": float(rank_less), "rank_more": float(rank_more),
            "statistic": float(test.statistic), "p_value": float(test.pvalue), "direction": direction}


def hourly_for(method, lead, pools, cfg):
    log = pd.read_csv(ROOT / LOGS[method])
    assert (log["lead"] == lead).all(), f"{LOGS[method]} is not a lead {lead} run"
    alloc = log.rename(columns={"target_hour": "hour"})[["pool", "hour", "gpus"]]
    hourly = replay(alloc, pools, cfg)
    w = cfg["cost"]
    hourly["cost"] = w["shortfall_weight"] * hourly["short"] + w["idle_weight"] * hourly["idle"]
    return hourly


def main():
    cfg = load_config()
    rq = cfg["rq3"]
    lead = rq["lead"]
    a, b = rq["without_learning"], rq["with_learning"]
    assert [a, b] == list(LOGS), "config agents don't match the logs this script reads"
    metrics = [rq["primary_metric"]] + rq["secondary_metrics"]
    pools = load_pools(cfg)

    hourly = {m: hourly_for(m, lead, pools, cfg) for m in LOGS}

    # The same totals as final_results.csv, so the two files can't disagree
    final = pd.read_csv(ROOT / "results/final_results.csv")
    for m in LOGS:
        expected = final[(final["method"] == m) & (final["lead"] == lead)].iloc[0]
        got = summarize(hourly[m], cfg)
        for col in metrics:
            assert np.isclose(got[col], expected[col]), f"{m} {col}: {got[col]} here vs {expected[col]} in final_results.csv"

    # ---- primary and secondary: all 360 pool-hours
    total = {m: summarize(hourly[m], cfg) for m in LOGS}
    add("primary", "all", "cost", total[a]["cost"], total[b]["cost"], better("cost", total[a]["cost"], total[b]["cost"]))
    add("primary", "all", "shortfall_hours", total[a]["shortfall_hours"], total[b]["shortfall_hours"],
        better("shortfall_hours", total[a]["shortfall_hours"], total[b]["shortfall_hours"]))
    add("primary", "all", "improves (lower cost, no more shortfall hours)", result=improves(total[a], total[b]))
    for m in rq["secondary_metrics"]:
        add("secondary", "all", m, total[a][m], total[b][m], better(m, total[a][m], total[b][m]))

    # ---- over time: each test day, then cumulative cost at the end of each day
    for day in sorted(hourly[a]["day"].unique()):
        per_day = {m: summarize(hourly[m][hourly[m]["day"] == day], cfg) for m in LOGS}
        compare("per_day", f"day {day}", metrics, per_day[a], per_day[b])
    for day in sorted(hourly[a]["day"].unique()):
        upto = {m: int(hourly[m].loc[hourly[m]["day"] <= day, "cost"].sum()) for m in LOGS}
        last_hour = int(hourly[a].loc[hourly[a]["day"] == day, "hour"].max())
        add("cumulative", f"end of day {day} (hour {last_hour})", "cumulative_cost", upto[a], upto[b],
            better("cost", upto[a], upto[b]))
    # From which hour on the learning agent's running total stays below (the crossing in figure d)
    running = {m: hourly[m].groupby("hour")["cost"].sum().cumsum() for m in LOGS}
    not_lower = running[b].index[running[b] >= running[a]]  # hours where learning's total isn't below
    if len(not_lower) == 0:
        stays_lower_from = int(running[a].index.min())
    elif not_lower.max() == running[a].index.max():
        stays_lower_from = "never"
    else:
        stays_lower_from = int(not_lower.max()) + 1
    add("cumulative", "all", "hour from which llm_agent_learning's cumulative cost stays lower", result=stays_lower_from)
    add("cumulative", "all", "hours where llm_agent_learning's cumulative cost is higher",
        result=f"{int((running[b] > running[a]).sum())} of {len(running[a])}")

    # ---- consistency: per pool
    lower_cost, improved = [], []
    for pool in sorted(hourly[a]["pool"].unique()):
        per_pool = {m: summarize(hourly[m][hourly[m]["pool"] == pool], cfg) for m in LOGS}
        compare("per_pool", pool, ["cost", "shortfall_hours"], per_pool[a], per_pool[b])
        if per_pool[b]["cost"] < per_pool[a]["cost"]:
            lower_cost.append(pool)
        if improves(per_pool[a], per_pool[b]) == "yes":
            improved.append(pool)
    n_pools = hourly[a]["pool"].nunique()
    add("consistency", "pools", "pools where llm_agent_learning has lower cost", result=f"{len(lower_cost)} of {n_pools}")
    add("consistency", "pools", "pools where llm_agent_learning improves (lower cost, no more shortfall hours)",
        result=f"{len(improved)} of {n_pools}")

    # ---- significance: paired hourly costs, same pool and hour
    pairs = hourly[a][["pool", "hour", "day", "needed", "allocated", "cost"]].merge(
        hourly[b][["pool", "hour", "allocated", "cost"]], on=["pool", "hour"],
        suffixes=("_llm_agent", "_llm_agent_learning"), validate="one_to_one")
    pairs["difference"] = pairs["cost_llm_agent_learning"] - pairs["cost_llm_agent"]
    diff = pairs["difference"]
    test = signed_rank_test(diff)
    level = rq["significance_level"]
    add("significance", "pool-hours", "pairs", result=len(pairs))
    add("significance", "pool-hours", "tied pairs (same cost, dropped from the test)", result=len(pairs) - test["non_tied"])
    add("significance", "pool-hours", "non-tied pairs (used by the test)", result=test["non_tied"])
    add("significance", "pool-hours", "pairs where llm_agent_learning costs less", result=int((diff < 0).sum()))
    add("significance", "pool-hours", "pairs where llm_agent_learning costs more", result=int((diff > 0).sum()))
    add("significance", "pool-hours", "mean hourly cost difference", result=float(diff.mean()))
    add("significance", "pool-hours", "median hourly cost difference", result=float(diff.median()))
    add("significance", "pool-hours", "wilcoxon statistic (smaller rank sum)", result=test["statistic"])
    add("significance", "pool-hours", "p_value (two-sided)", result=test["p_value"])
    add("significance", "pool-hours", f"p_value below {level}", result="yes" if test["p_value"] < level else "no")
    add("significance", "pool-hours", "direction (larger rank sum)", result=test["direction"])

    # The same test inside each pool: five separate tests, not corrected for multiple comparisons
    for pool, g in pairs.groupby("pool"):
        d = g["difference"]
        if (d != 0).sum() == 0:
            add("significance_per_pool", pool, "wilcoxon", result="no test: every pair tied")
            continue
        t = signed_rank_test(d)
        add("significance_per_pool", pool, "non-tied pairs (used by the test)", result=t["non_tied"])
        add("significance_per_pool", pool, "rank sum where llm_agent_learning costs less", result=t["rank_less"])
        add("significance_per_pool", pool, "rank sum where llm_agent_learning costs more", result=t["rank_more"])
        add("significance_per_pool", pool, "wilcoxon statistic (smaller rank sum)", result=t["statistic"])
        add("significance_per_pool", pool, "p_value (two-sided)", result=t["p_value"])
        add("significance_per_pool", pool, f"p_value below {level}", result="yes" if t["p_value"] < level else "no")
        add("significance_per_pool", pool, "direction (larger rank sum)", result=t["direction"])

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results/rq3_evaluation.csv", index=False)
    pairs.sort_values(["pool", "hour"]).to_csv(ROOT / "results/rq3_hourly_costs.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"RQ3: {rq['question']}\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nSaved results/rq3_evaluation.csv and results/rq3_hourly_costs.csv")


if __name__ == "__main__":
    main()
