"""
Builds each scaling method's hourly GPU decisions as a table with columns
pool, hour, gpus. The simulator then scores these tables.

The five existing baselines are rebuilt here exactly as in scripts/baselines.py,
so the new scripts can score them without touching the original file.
"""

import numpy as np
import pandas as pd

from src.common import check_lead_time, gpus_from_demand


def as_allocation(df, values):
    out = df[["pool", "hour"]].copy()
    out["gpus"] = np.asarray(values)
    return out


def reactive(pools, lead):
    """Run what was needed `lead` hours ago in the same pool."""
    by_pool = pools.groupby("pool")
    gpus = by_pool["gpus_needed"].shift(lead)
    source_hour = by_pool["hour"].shift(lead)

    known = source_hour.notna()
    check_lead_time(pools.loc[known, "hour"], lead, source_hour[known], "reactive")
    return as_allocation(pools, gpus)


def existing_baselines(pools, cfg):
    """The five baselines already in the submitted report (lead 1)."""
    b = cfg["baselines"]
    react = reactive(pools, b["reactive_shift"])

    # Yesterday's value at the same hour; the 24-hour shift is well inside any lead
    yesterday = pools.groupby("pool")["gpus_needed"].shift(b["yesterday_shift"])

    return {
        "reactive": react,
        "yesterday": as_allocation(pools, yesterday),
        "buffer": as_allocation(pools, np.ceil(react["gpus"] * b["buffer_factor"])),
        "alibaba": as_allocation(pools, pools["gpu_count"]),
        "hindsight": as_allocation(pools, pools["gpus_needed"]),
    }


def conformal_reactive(conformal, reactive_alloc):
    """No-LLM rule that also looks at recent demand ("system state"): run the
    larger of the conformal upper bound and what was needed h hours ago."""
    both = conformal.merge(reactive_alloc, on=["pool", "hour"], suffixes=("_conf", "_react"), validate="one_to_one")
    return as_allocation(both, np.maximum(both["gpus_conf"], both["gpus_react"]))


def forecast_methods(ranges, pools, cfg, lead):
    """point_forecast, fixed_margin and conformal_upper at one lead time.

    ranges: rows of data/processed/ranges.csv (already lead-checked when built)
    """
    r = ranges[ranges["lead"] == lead].copy()
    r["hour"] = r["target_hour"]
    capacity = pools.groupby("pool")["capacity"].first()

    out = {"point_forecast": [], "fixed_margin": [], "conformal_upper": []}
    for pool, g in r.groupby("pool"):
        cap = capacity[pool]
        pmax = cfg["pools"][pool]["max_gpus"]
        lo = cfg["min_gpus"]
        out["point_forecast"].append(as_allocation(g, gpus_from_demand(g["forecast_demand"], cap, pmax, lo)))
        out["fixed_margin"].append(as_allocation(g, gpus_from_demand(g["fixed_upper"], cap, pmax, lo)))
        out["conformal_upper"].append(as_allocation(g, gpus_from_demand(g["adaptive_upper"], cap, pmax, lo)))

    return {name: pd.concat(parts, ignore_index=True) for name, parts in out.items()}
