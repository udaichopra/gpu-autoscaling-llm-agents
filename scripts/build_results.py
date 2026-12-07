"""
Steps 5-8 scoring: builds every method's hourly GPU decisions, replays them in
the simulator and writes the final results tables.

Methods (all clipped to [1, pool max] by the simulator):
  lead 1 only   reactive, yesterday, buffer, alibaba, hindsight (existing baselines)
  leads 1-3     reactive (needed h hours ago), buffer = ceil(1.2 x reactive at lead h),
                point_forecast, fixed_margin, conformal_upper,
                conformal_reactive = max(conformal_upper, reactive)
  lead 1 only   fixed_margin_naive, conformal_upper_naive (same rules on the
                seasonal naive forecast, as a robustness check)
  from logs     llm_agent (lead 1), llm_agent_learning (leads 1-3), scored only
                once a log has all 360 decisions

Run from the project root (again after each agent run):
    python scripts/build_results.py

Outputs:
    results/final_results.csv          method, lead, all metrics
    results/final_results_by_pool.csv  same per pool
    results/final_results_by_day.csv   same per test day
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import numpy as np
import pandas as pd

from src.common import ROOT, load_config, load_pools, set_seed
from src.methods import as_allocation, conformal_reactive, existing_baselines, forecast_methods, reactive
from src.simulator import score

AGENT_LOGS = [
    ("llm_agent", 1, "results/agent_log_nolearn.csv"),
    ("llm_agent_learning", 1, "results/agent_log_learning.csv"),
    ("llm_agent_learning", 2, "results/agent_log_learning_lead2.csv"),
    ("llm_agent_learning", 3, "results/agent_log_learning_lead3.csv"),
]


def collect_methods(pools, cfg):
    """Return a list of (method, lead, allocation table)."""
    methods = [(name, 1, alloc) for name, alloc in existing_baselines(pools, cfg).items()]

    ranges = pd.read_csv(ROOT / "data/processed/ranges.csv")
    for lead in cfg["leads"]:
        react = reactive(pools, lead)
        if lead > 1:  # lead 1 versions are the existing baselines above
            methods.append(("reactive", lead, react))
            # Same rule as the lead-1 buffer; the simulator caps it at the pool max like every method
            buffer = as_allocation(pools, np.ceil(react["gpus"] * cfg["baselines"]["buffer_factor"]))
            methods.append(("buffer", lead, buffer))
        fm = forecast_methods(ranges, pools, cfg, lead)
        fm["conformal_reactive"] = conformal_reactive(fm["conformal_upper"], react)
        methods += [(name, lead, alloc) for name, alloc in fm.items()]

    naive = forecast_methods(pd.read_csv(ROOT / "data/processed/ranges_naive.csv"), pools, cfg, 1)
    methods.append(("fixed_margin_naive", 1, naive["fixed_margin"]))
    methods.append(("conformal_upper_naive", 1, naive["conformal_upper"]))

    # A point forecast from seasonal naive is exactly the existing "yesterday" baseline
    yesterday = existing_baselines(pools, cfg)["yesterday"]
    same = naive["point_forecast"].merge(yesterday, on=["pool", "hour"], suffixes=("_naive", "_yday"))
    assert (same["gpus_naive"] == same["gpus_yday"]).all(), "naive point forecast should equal yesterday"

    expected_decisions = len(cfg["pools"]) * len(range(cfg["hours"]["test"][0], cfg["hours"]["test"][1] + 1))
    for name, lead, path in AGENT_LOGS:
        log_path = ROOT / path
        if not log_path.exists():
            continue
        log = pd.read_csv(log_path)
        if len(log) != expected_decisions:
            print(f"skipping {path}: {len(log)} decisions, need {expected_decisions}")
            continue
        assert (log["lead"] == lead).all(), f"{path} has the wrong lead"
        methods.append((name, lead, log.rename(columns={"target_hour": "hour"})[["pool", "hour", "gpus"]]))
    return methods


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    pools = load_pools(cfg)

    overall, by_pool, by_day = [], [], []
    for method, lead, alloc in collect_methods(pools, cfg):
        o, p, d = score(alloc, pools, cfg)
        overall.append({"method": method, "lead": lead, **o})
        by_pool.append(p.assign(method=method, lead=lead))
        by_day.append(d.assign(method=method, lead=lead))

    overall = pd.DataFrame(overall)
    by_pool = pd.concat(by_pool, ignore_index=True)
    by_day = pd.concat(by_day, ignore_index=True)
    front = ["method", "lead"]
    by_pool = by_pool[front + [c for c in by_pool.columns if c not in front]]
    by_day = by_day[front + [c for c in by_day.columns if c not in front]]

    overall.to_csv(ROOT / "results/final_results.csv", index=False)
    by_pool.to_csv(ROOT / "results/final_results_by_pool.csv", index=False)
    by_day.to_csv(ROOT / "results/final_results_by_day.csv", index=False)

    pd.set_option("display.width", 220)
    fmt = lambda x: f"{x:.4f}"
    print("Lead 1:")
    print(overall[overall["lead"] == 1].to_string(index=False, float_format=fmt))
    print("\nLeads 2 and 3:")
    print(overall[overall["lead"] > 1].sort_values(["method", "lead"]).to_string(index=False, float_format=fmt))
    print("\nSaved results/final_results.csv, results/final_results_by_pool.csv, results/final_results_by_day.csv")


if __name__ == "__main__":
    main()
