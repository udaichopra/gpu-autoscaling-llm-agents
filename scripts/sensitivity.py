"""
Step 2: capacity sensitivity check.

The capacity of one GPU is an assumption (the busiest training hour was "just
enough"). Here I make that capacity 20% smaller and 20% larger, recompute how
many GPUs each hour needed, rebuild the simple baselines from the new numbers
and score them again. If the ranking of the methods stays the same, the
conclusions don't depend much on the exact capacity guess.

Run from the project root:
    python scripts/sensitivity.py

Output:
    results/sensitivity.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import numpy as np
import pandas as pd

from src.common import ROOT, load_config, load_pools, set_seed
from src.methods import existing_baselines
from src.simulator import score

# Factor 1.0 must give back the submitted table (buffer capped at the pool max)
EXPECTED_AT_1 = {
    "reactive": (97, 1099, 1545, 14130),
    "yesterday": (78, 723, 11372, 24333),
    "buffer": (41, 317, 3623, 16990),
    "alibaba": (0, 0, 47274, 60958),
    "hindsight": (0, 0, 0, 13684),
}
COUNTS = ["shortfall_hours", "shortfall_gpu_hours", "idle_gpu_hours", "total_gpu_hours"]


def ranking(table, column):
    """Methods ordered from best (lowest) to worst; ties share a place."""
    ordered = table.sort_values([column, "method"])
    places = ordered[column].rank(method="min").astype(int)
    return [f"{p}.{m}" for p, m in zip(places, ordered["method"])]


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    pools = load_pools(cfg)
    test_start = cfg["hours"]["test"][0]

    rows = []
    for factor in cfg["sensitivity"]["capacity_factors"]:
        df = pools.copy()
        df["capacity"] = df["capacity"] * factor
        df["gpus_needed"] = np.ceil(df["demand"] / df["capacity"]).clip(lower=cfg["min_gpus"]).astype(int)

        if factor == 1.0:
            assert (df["gpus_needed"] == pools["gpus_needed"]).all(), "factor 1.0 changed gpus_needed"

        # A smaller capacity can push "needed" above what the pool physically has;
        # those hours are short for every method, even hindsight
        test = df[df["hour"] >= test_start]
        over_max = int((test["gpus_needed"] > test["pool_max"]).sum())
        print(f"factor {factor}: test hours where needed > pool max: {over_max}")

        for method, alloc in existing_baselines(df, cfg).items():
            overall, _, _ = score(alloc, df, cfg)
            rows.append({"capacity_factor": factor, "method": method, **overall})

    results = pd.DataFrame(rows)
    out = ROOT / "results/sensitivity.csv"
    results.to_csv(out, index=False)

    # Factor 1.0 has to reproduce the expected table exactly
    at_1 = results[results["capacity_factor"] == 1.0].set_index("method")
    problems = [
        f"{m}: got {tuple(int(v) for v in at_1.loc[m, COUNTS])}, expected {exp}"
        for m, exp in EXPECTED_AT_1.items()
        if tuple(int(v) for v in at_1.loc[m, COUNTS]) != exp
    ]
    print("\nFactor 1.0 reproduces the expected table:", "PASS" if not problems else "FAIL")
    for p in problems:
        print("    ", p)

    pd.set_option("display.width", 200)
    print()
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    for column in ["cost", "shortfall_hours"]:
        print(f"\nRanking by {column} (best first):")
        orders = {}
        for factor, g in results.groupby("capacity_factor"):
            orders[factor] = ranking(g, column)
            print(f"  factor {factor}: {', '.join(orders[factor])}")
        same = len({tuple(o) for o in orders.values()}) == 1
        print(f"  ranking by {column} {'does NOT change' if same else 'CHANGES'} across factors")

    print(f"\nSaved {out.relative_to(ROOT)}")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
