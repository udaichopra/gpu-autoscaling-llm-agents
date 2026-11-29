import pandas as pd
from pathlib import Path

df = pd.read_csv("data/processed/pools.csv")

print(df.head())
print(df.columns.tolist())

df["is_zero"] = df["qps_norm"]==0

print(df["is_zero"].sum()) 

df["zero_gpu_hours"]=df["gpu_count"].where(df["is_zero"],0)

summary =df.groupby("pool").agg(
    total_hours=("hour", "count"),
    zero_hours=("is_zero", "sum"),
    total_gpu_hours=("gpu_count","sum"),
    zero_gpu_hours=("zero_gpu_hours", "sum"),

)
summary["pct_zero"]= 100 * summary["zero_gpu_hours"]/summary["total_gpu_hours"]
print(summary.round(1))


Path("results").mkdir(exist_ok=True)
summary.to_csv("results/zero_traffic.csv")