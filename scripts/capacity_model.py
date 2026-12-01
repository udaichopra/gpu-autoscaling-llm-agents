import numpy as np
import pandas as pd

TRAIN_END = 96   # hours 0-95 are training, 96-167 are testing

df = pd.read_csv("data/processed/pools.csv")
df = df.sort_values(["pool", "hour"]).reset_index(drop=True)

df["tokens"] = df["input_tokens"] + df["output_tokens"]

missing = df[(df["qps_norm"] > 0) & (df["tokens"].isna())]
print("Hours with traffic but no token data:", len(missing))
df["tokens"] = df.groupby("pool")["tokens"].transform(lambda s: s.ffill().bfill())
print(missing[["pool", "hour", "qps_norm", "input_tokens", "output_tokens"]])
df["demand"] = (df["qps_norm"] * df["tokens"]).fillna(0) 

train = df[df["hour"] < TRAIN_END].copy()
train["demand_per_gpu"] = train["demand"] / train["gpu_count"]
capacity = train.groupby("pool")["demand_per_gpu"].max()
print(capacity)
df["capacity"] = df["pool"].map(capacity)
df["gpus_needed"] = np.ceil(df["demand"] / df["capacity"]).clip(lower=1).astype(int)

still_missing = df[(df["qps_norm"] > 0) & (df["tokens"].isna())]
print("Gaps left after filling:", len(still_missing))

check = df.groupby("pool").agg(
    avg_needed=("gpus_needed", "mean"),
    max_needed=("gpus_needed", "max"),
    avg_alibaba=("gpu_count", "mean"),
    max_alibaba=("gpu_count", "max"),
)
print(check.round(1))

df.to_csv("data/processed/pools_needed.csv", index=False)