"""
Step 1 check: rebuilds the five existing baselines, scores them with the new
simulator (src/simulator.py), and checks the numbers are exactly the ones in
the submitted report (results/baselines.csv and results/baselines_by_pool.csv).

If the simulator disagreed with those numbers, every later result would be
suspect, so this prints PASS or the exact mismatch for each check.

Run from the project root:
    python scripts/check_scoring.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import pandas as pd

from src.common import ROOT, load_config, load_pools, set_seed
from src.methods import existing_baselines
from src.simulator import score

COUNTS = ["shortfall_hours", "shortfall_gpu_hours", "idle_gpu_hours", "total_gpu_hours"]

# The overall table from the submitted report, typed in by hand on purpose so
# the check doesn't only compare the code against its own output
EXPECTED = pd.DataFrame(
    [
        ["reactive", 97, 1099, 1545, 14130],
        ["yesterday", 78, 723, 11372, 24333],
        ["buffer", 41, 317, 3791, 17158],
        ["alibaba", 0, 0, 47274, 60958],
        ["hindsight", 0, 0, 0, 13684],
    ],
    columns=["method"] + COUNTS,
)

# With the pool limits every method follows, only buffer changes: in 12 test
# hours ceil(reactive x 1.2) went above the pool max. Capping it was agreed at
# Checkpoint 1; shortfall is unchanged, 168 idle GPU-hours disappear.
EXPECTED_WITH_LIMITS = EXPECTED.copy()
EXPECTED_WITH_LIMITS.loc[EXPECTED_WITH_LIMITS["method"] == "buffer", ["idle_gpu_hours", "total_gpu_hours"]] = [
    3623,
    16990,
]


def differences(got, expected, keys):
    """List every cell where the two tables disagree."""
    merged = got.merge(expected, on=keys, how="outer", suffixes=("_got", "_expected"), indicator=True)
    problems = []
    for _, row in merged.iterrows():
        if row["_merge"] != "both":
            problems.append(f"{[row[k] for k in keys]} only in {row['_merge']}")
            continue
        for c in COUNTS:
            if row[f"{c}_got"] != row[f"{c}_expected"]:
                problems.append(
                    f"{[row[k] for k in keys]} {c}: got {row[f'{c}_got']}, expected {row[f'{c}_expected']}"
                )
    return problems


def report(title, problems):
    print(f"{title}: {'PASS' if not problems else 'FAIL'}")
    for p in problems:
        print("    ", p)
    return not problems


def score_all(baselines, pools, cfg, apply_limits):
    overall, by_pool = [], []
    for method, alloc in baselines.items():
        o, p, _ = score(alloc, pools, cfg, apply_limits)
        overall.append({"method": method, **o})
        by_pool.append(p.assign(method=method))
    return pd.DataFrame(overall), pd.concat(by_pool, ignore_index=True)


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    pools = load_pools(cfg)  # also checks every pool max against the trace
    all_ok = True

    # 1. Capacities match the values in the report (to 6 decimals)
    cap_problems = []
    for pool, cap in pools.groupby("pool")["capacity"].first().items():
        if abs(cap - cfg["pools"][pool]["capacity"]) > 5e-7:
            cap_problems.append(f"{pool}: data {cap:.6f}, expected {cfg['pools'][pool]['capacity']:.6f}")
    print("Pool max GPUs match the trace: PASS")
    all_ok &= report("Capacity values match", cap_problems)

    baselines = existing_baselines(pools, cfg)

    # 2. Without pool limits the simulator must match the submitted numbers
    #    exactly, because scripts/baselines.py did not clip anything
    raw, raw_pool = score_all(baselines, pools, cfg, apply_limits=False)
    saved = pd.read_csv(ROOT / "results/baselines.csv")
    saved_pool = pd.read_csv(ROOT / "results/baselines_by_pool.csv")
    all_ok &= report("Simulator vs expected table (no pool limits)", differences(raw, EXPECTED, ["method"]))
    all_ok &= report("Simulator vs results/baselines.csv (no pool limits)", differences(raw, saved, ["method"]))
    all_ok &= report(
        "Simulator vs results/baselines_by_pool.csv (no pool limits)",
        differences(raw_pool, saved_pool, ["pool", "method"]),
    )

    # 3. The project rule: every method is clipped to [1, pool max]
    limited, _ = score_all(baselines, pools, cfg, apply_limits=True)
    all_ok &= report(
        "Simulator vs expected table with capped buffer (pool limits applied)",
        differences(limited, EXPECTED_WITH_LIMITS, ["method"]),
    )

    test = pools[pools["hour"] >= cfg["hours"]["test"][0]]
    for method, alloc in baselines.items():
        a = alloc.merge(test[["pool", "hour", "pool_max"]], on=["pool", "hour"])
        over = int((a["gpus"] > a["pool_max"]).sum())
        under = int((a["gpus"] < cfg["min_gpus"]).sum())
        if over or under:
            print(f"     note: before capping, {method} was above the pool max in {over} and below 1 GPU in {under} test hours")

    pd.set_option("display.width", 200)
    print("\nScored table, pool limits applied (all metrics):")
    print(limited.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nOVERALL:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
