"""
Looks inside the apps that have both traffic (qps_norm) and GPU count,
since those are the only ones we can actually use for auto-scaling.

Run from the project root:
    python scripts/explore_apps.py
"""

import pandas as pd

DATA_PATH = "data/raw/app_metrics.csv"
REQUIRED_METRICS = {"qps_norm", "gpu_count"}


def load_trace(path):
    return pd.read_csv(path, na_values=["\\N"])


def find_usable_apps(df):
    # An app is only useful if we can see its traffic AND how many GPUs it used
    usable = []
    for app_id, group in df.groupby("app_id"):
        if REQUIRED_METRICS.issubset(group["metric"].unique()):
            usable.append(app_id)
    return usable


def describe_app(df, app_id):
    app = df[df["app_id"] == app_id]

    print("=" * 70)
    print(f"App {app_id[:16]}  ({len(app)} rows)")
    print("=" * 70)

    # Each series is one stream of measurements, split by GPU type and stage
    for series_id, series in app.groupby("series_id"):
        gpu = series["gpu_type"].dropna().unique()
        role = series["pd_role"].dropna().unique()

        gpu_label = gpu[0][:12] if len(gpu) else "none"
        role_label = role[0] if len(role) else "none"
        metrics = ", ".join(sorted(series["metric"].unique()))

        print(f"{series_id[:14]}  gpu={gpu_label:<12}  role={role_label:<8}  {metrics}")
    print()


def main():
    df = load_trace(DATA_PATH)
    usable_apps = find_usable_apps(df)

    print(f"Apps with both traffic and GPU count: {len(usable_apps)}\n")
    for app_id in usable_apps:
        describe_app(df, app_id)


if __name__ == "__main__":
    main()