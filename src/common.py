"""
Small helpers shared by all the new scripts: reading the config file,
loading the pool table in a fixed order, seeding, pool limits and the
lead-time rule. Keeping them in one place means every script follows
exactly the same rules.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.json"


def load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


def set_seed(seed):
    # torch and Ollama get the same seed inside the scripts that use them
    random.seed(seed)
    np.random.seed(seed)


def load_pools(cfg):
    """Load pools_needed.csv sorted by pool then hour, and sanity-check it."""
    df = pd.read_csv(ROOT / cfg["data_file"])
    df["hour"] = df["hour"].astype(int)

    # Every shift and rolling window later on depends on this order
    df = df.sort_values(["pool", "hour"]).reset_index(drop=True)

    expected_pools = sorted(cfg["pools"])
    assert sorted(df["pool"].unique()) == expected_pools, "pool list differs from config"

    first, last = cfg["hours"]["first"], cfg["hours"]["last"]
    for pool, g in df.groupby("pool"):
        assert list(g["hour"]) == list(range(first, last + 1)), f"{pool} is missing hours"
        # The pool max in the config must be what the trace actually shows
        trace_max = int(g["gpu_count"].max())
        assert trace_max == cfg["pools"][pool]["max_gpus"], (
            f"{pool}: trace max {trace_max} != config {cfg['pools'][pool]['max_gpus']}"
        )

    df["pool_max"] = df["pool"].map(lambda p: cfg["pools"][p]["max_gpus"])
    return df


def pool_max_of(cfg, pool):
    return cfg["pools"][pool]["max_gpus"]


def clip_to_pool(gpus, pool_max, min_gpus=1):
    """Pool limits for every method: at least 1 GPU, at most the pool max."""
    return np.clip(gpus, min_gpus, pool_max)


def gpus_from_demand(demand, capacity, pool_max, min_gpus=1):
    """Turn a demand value into a whole number of GPUs inside the pool limits."""
    return clip_to_pool(np.ceil(np.asarray(demand, dtype=float) / capacity), pool_max, min_gpus).astype(int)


# How many times each lead-time check has passed in this process (used by the sanity check)
LEAD_CHECKS_PASSED = {}


def check_lead_time(target_hour, lead, latest_hour_used, what=""):
    """The key rule: a decision for hour t is made at t - lead, so it may
    only use information from hours <= t - lead. Works on single numbers or arrays."""
    target_hour = np.asarray(target_hour)
    latest_hour_used = np.asarray(latest_hour_used)
    ok = latest_hour_used <= target_hour - lead
    assert np.all(ok), (
        f"lead-time leak {what}: lead {lead}, first bad target "
        f"{np.broadcast_to(target_hour, ok.shape)[~ok][0]}"
    )
    LEAD_CHECKS_PASSED[what] = LEAD_CHECKS_PASSED.get(what, 0) + ok.size


def test_hours(cfg):
    first, last = cfg["hours"]["test"]
    return list(range(first, last + 1))


def day_of(hour, cfg):
    """Test day number (1, 2 or 3) for a test hour."""
    for i, (start, end) in enumerate(cfg["hours"]["test_days"], start=1):
        if start <= hour <= end:
            return i
    raise ValueError(f"hour {hour} is not a test hour")
