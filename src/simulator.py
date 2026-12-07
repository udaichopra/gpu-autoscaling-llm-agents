"""
Trace-driven simulator. It replays the test hours (96 to 167) of the trace
one hour at a time: each method has already said how many GPUs it would run
for each pool-hour, the simulator applies the pool limits, compares that with
the GPUs actually needed, and adds up the results.

The same metrics are reported overall, per pool and per test day, so every
method is scored in exactly the same way.
"""

import numpy as np
import pandas as pd

from src.common import clip_to_pool, day_of

METRIC_COLUMNS = [
    "shortfall_hours",
    "shortfall_gpu_hours",
    "idle_gpu_hours",
    "total_gpu_hours",
    "utilization",
    "cost",
    "total_vs_hindsight",
]


def replay(allocation, pools, cfg, apply_limits=True):
    """Replay the test hours and return one row per pool-hour.

    allocation: DataFrame with columns pool, hour, gpus (the method's decisions)
    pools:      the pool table from load_pools (has gpus_needed and pool_max)
    """
    first, last = cfg["hours"]["test"]
    test = pools[(pools["hour"] >= first) & (pools["hour"] <= last)]
    test = test[["pool", "hour", "gpus_needed", "pool_max"]]

    merged = test.merge(
        allocation[["pool", "hour", "gpus"]], on=["pool", "hour"], how="left", validate="one_to_one"
    )
    if merged["gpus"].isna().any():
        missing = merged[merged["gpus"].isna()][["pool", "hour"]]
        raise ValueError(f"method has no decision for {len(missing)} pool-hours, e.g.\n{missing.head()}")
    if not np.all(merged["gpus"] == np.floor(merged["gpus"])):
        raise ValueError("allocations must be whole numbers of GPUs")

    min_gpus = cfg["min_gpus"]
    merged = merged.sort_values(["hour", "pool"]).reset_index(drop=True)

    rows = []
    for r in merged.itertuples(index=False):  # one simulated hour per pool
        allocated = int(r.gpus)
        hindsight = int(r.gpus_needed)
        if apply_limits:
            allocated = int(clip_to_pool(allocated, r.pool_max, min_gpus))
            hindsight = int(clip_to_pool(hindsight, r.pool_max, min_gpus))

        needed = int(r.gpus_needed)
        rows.append({
            "pool": r.pool,
            "hour": r.hour,
            "day": day_of(r.hour, cfg),
            "allocated": allocated,
            "needed": needed,
            "short": max(needed - allocated, 0),
            "idle": max(allocated - needed, 0),
            "served": min(needed, allocated),
            "hindsight": hindsight,
        })
    return pd.DataFrame(rows)


def summarize(hourly, cfg):
    """Turn replayed hours into the project metrics."""
    total = int(hourly["allocated"].sum())
    short_gpu = int(hourly["short"].sum())
    idle_gpu = int(hourly["idle"].sum())
    return {
        "shortfall_hours": int((hourly["short"] > 0).sum()),
        "shortfall_gpu_hours": short_gpu,
        "idle_gpu_hours": idle_gpu,
        "total_gpu_hours": total,
        "utilization": hourly["served"].sum() / total,
        "cost": cfg["cost"]["shortfall_weight"] * short_gpu + cfg["cost"]["idle_weight"] * idle_gpu,
        "total_vs_hindsight": total / hourly["hindsight"].sum(),
    }


def score(allocation, pools, cfg, apply_limits=True):
    """Score one method. Returns (overall dict, per-pool table, per-day table)."""
    hourly = replay(allocation, pools, cfg, apply_limits)
    overall = summarize(hourly, cfg)

    by_pool = pd.DataFrame([{"pool": p, **summarize(g, cfg)} for p, g in hourly.groupby("pool")])
    by_day = pd.DataFrame([{"day": d, **summarize(g, cfg)} for d, g in hourly.groupby("day")])
    return overall, by_pool, by_day
