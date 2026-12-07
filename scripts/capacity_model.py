# Capacity model: works out how many GPUs each pool actually needed per hour.
# The trace doesn't say how much one GPU can handle, so I assume Alibaba's
# busiest training hour was just enough and use that as the capacity.

import numpy as np
import pandas as pd

TRAIN_END = 96  # hours 0-95 for training, 96-167 for testing

df = pd.read_csv("data/processed/pools.csv")
df = df.sort_values(["pool", "hour"]).reset_index(drop=True)

# Demand = traffic x tokens, since long requests are more work than short ones
df["tokens"] = df["input_tokens"] + df["output_tokens"]

# A few hours have traffic but no token data (mostly when traffic turns on/off)
missing = df[(df["qps_norm"] > 0) & (df["tokens"].isna())]
print("Hours with traffic but no token data:", len(missing))
print(missing[["pool", "hour", "qps_norm", "input_tokens", "output_tokens"]])

# Fill those from nearby hours in the same pool
df["tokens"] = df.groupby("pool")["tokens"].transform(lambda s: s.ffill().bfill())

still_missing = df[(df["qps_norm"] > 0) & (df["tokens"].isna())]
print("Gaps left after filling:", len(still_missing))

df["demand"] = (df["qps_norm"] * df["tokens"]).fillna(0)

# Capacity per GPU, using training hours only so the test hours stay unseen
train = df[df["hour"] < TRAIN_END].copy()
train["demand_per_gpu"] = train["demand"] / train["gpu_count"]
capacity = train.groupby("pool")["demand_per_gpu"].max()
print(capacity)

# GPUs needed = demand / capacity, rounded up, never below 1
df["capacity"] = df["pool"].map(capacity)
df["gpus_needed"] = np.ceil(df["demand"] / df["capacity"]).clip(lower=1).astype(int)

# Compare with what Alibaba actually ran
check = df.groupby("pool").agg(
    avg_needed=("gpus_needed", "mean"),
    max_needed=("gpus_needed", "max"),
    avg_alibaba=("gpu_count", "mean"),
    max_alibaba=("gpu_count", "max"),
)
print(check.round(1))

df.to_csv("data/processed/pools_needed.csv", index=False)