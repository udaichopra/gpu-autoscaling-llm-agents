# Baselines: simple scaling rules to compare my method against later.
# Each rule only uses past hours, like a real system would.

import numpy as np
import pandas as pd
TEST_START = 96

df = pd.read_csv("data/processed/pools_needed.csv")
df = df.sort_values(["pool", "hour"]).reset_index(drop=True)

needed_by_pool = df.groupby("pool")["gpus_needed"]

df["reactive"] = needed_by_pool.shift(1)
df["yesterday"] = needed_by_pool.shift(24)
df["buffer"] = np.ceil(df["reactive"] * 1.2)
df["alibaba"] = df["gpu_count"]
df["hindsight"] = df["gpus_needed"]


test = df[df["hour"] >= TEST_START].copy()

methods = ["reactive", "yesterday", "buffer", "alibaba", "hindsight"]
rows = []

for m in methods:
    short = (test["gpus_needed"] - test[m]).clip(lower=0)
    idle = (test[m] - test["gpus_needed"]).clip(lower=0)
    rows.append({
        "method": m,
        "shortfall_hours": int((short > 0).sum()),
        "shortfall_gpu_hours": short.sum(),
        "idle_gpu_hours": idle.sum(),
        "total_gpu_hours": test[m].sum(),
    })

results = pd.DataFrame(rows)
print(results)
results.to_csv("results/baselines.csv", index=False)

pool_rows = []

for pool, g in test.groupby("pool"):
    for m in methods:
        short = (g["gpus_needed"] - g[m]).clip(lower=0)
        idle = (g[m] - g["gpus_needed"]).clip(lower=0)
        pool_rows.append({
            "pool": pool,
            "method": m,
            "shortfall_hours": int((short > 0).sum()),
            "shortfall_gpu_hours": short.sum(),
            "idle_gpu_hours": idle.sum(),
            "total_gpu_hours": g[m].sum(),
        })

by_pool = pd.DataFrame(pool_rows)
print(by_pool.to_string(index=False))
by_pool.to_csv("results/baselines_by_pool.csv", index=False)