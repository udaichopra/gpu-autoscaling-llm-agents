"""
Quick first look at the Alibaba MaaS trace (app_metrics.csv).

Run from the project root:
    python scripts/explore_data.py
"""

import pandas as pd

DATA_PATH = "data/raw/app_metrics.csv"


def load_trace(path):
    # Alibaba writes missing values as \N, so tell pandas to treat those as empty
    return pd.read_csv(path, na_values=["\\N"])


def short_id(full_id, length=16):
    # The IDs are long hashes, so trim them to keep the output readable
    return full_id[:length]


def main():
    df = load_trace(DATA_PATH)

    hours = (df["time_s"].max() - df["time_s"].min()) / 3600

    print("Overview")
    print(f"  Rows:          {len(df)}")
    print(f"  Apps:          {df['app_id'].nunique()}")
    print(f"  Series:        {df['series_id'].nunique()}")
    print(f"  Hourly points: {df['time_s'].nunique()}")
    print(f"  Time span:     {hours:.0f} hours")

    print("\nHow often each metric shows up")
    print(df["metric"].value_counts().to_string())

    print("\nRows per app")
    rows_per_app = df.groupby("app_id").size()
    for app_id, count in rows_per_app.items():
        print(f"  {short_id(app_id)}  {count}")

    print("\nMetrics recorded for each app")
    for app_id, group in df.groupby("app_id"):
        metrics = ", ".join(sorted(group["metric"].unique()))
        print(f"  {short_id(app_id)}  {metrics}")

    print("\nGPU types:", len(df["gpu_type"].dropna().unique()))
    print("PD roles: ", ", ".join(df["pd_role"].dropna().unique()))


if __name__ == "__main__":
    main()