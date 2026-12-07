"""
Joins the separate Alibaba series into one table per GPU pool
(an app running on one GPU type), then plots each pool's week.

Run from the project root:
    python scripts/build_pools.py

Outputs:
    data/processed/pools.csv
    results/figures/pool_<id>.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path("data/raw/app_metrics.csv")
OUTPUT_TABLE = Path("data/processed/pools.csv")
FIGURE_DIR = Path("results/figures")

# A pool needs all three of these to be useful for auto-scaling
REQUIRED_METRICS = {"qps_norm", "gpu_count", "input_tokens"}


def load_trace(path):
    return pd.read_csv(path, na_values=["\\N"])


def pool_label(app_id, gpu_type):
    # Short, readable name like "6eeb548f_31598c9e"
    return f"{app_id.replace('app_', '')[:8]}_{gpu_type.replace('gpu_', '')[:8]}"


def build_pool(group):
    """Turn one app + GPU type into a table with one row per hour."""
    # If any metric comes from more than one series, we can't tell which
    # traffic goes with which GPU count, so skip this pool for now
    series_per_metric = group.groupby("metric")["series_id"].nunique()
    if (series_per_metric > 1).any():
        return None
    if not REQUIRED_METRICS.issubset(series_per_metric.index):
        return None

    table = group.pivot_table(index="time_s", columns="metric", values="value")
    table = table.sort_index()
    table["hour"] = (table.index - table.index.min()) / 3600
    return table.reset_index()


def plot_pool(name, table):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(table["hour"], table["qps_norm"])
    axes[0].set_ylabel("Traffic (normalized)")

    axes[1].plot(table["hour"], table["gpu_count"], color="tab:orange")
    axes[1].set_ylabel("GPUs used")

    axes[2].plot(table["hour"], table["input_tokens"], label="input")
    axes[2].plot(table["hour"], table["output_tokens"], label="output")
    axes[2].set_ylabel("Avg tokens")
    axes[2].set_xlabel("Hour of the week")
    axes[2].legend()

    fig.suptitle(f"GPU pool {name}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"pool_{name}.png", dpi=120)
    plt.close(fig)


def main():
    df = load_trace(DATA_PATH)
    df = df.dropna(subset=["gpu_type"])

    OUTPUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    pools = []
    skipped = []

    for (app_id, gpu_type), group in df.groupby(["app_id", "gpu_type"]):
        if not REQUIRED_METRICS.intersection(group["metric"].unique()):
            continue  # this app/GPU has no traffic data at all

        name = pool_label(app_id, gpu_type)
        table = build_pool(group)

        if table is None:
            skipped.append(name)
            continue

        table.insert(0, "pool", name)
        pools.append(table)
        plot_pool(name, table)

    all_pools = pd.concat(pools, ignore_index=True)
    all_pools.to_csv(OUTPUT_TABLE, index=False)

    print(f"Built {len(pools)} pools, saved to {OUTPUT_TABLE}")
    if skipped:
        print(f"Skipped (ambiguous or incomplete): {', '.join(skipped)}")

    print("\nQuick summary per pool")
    for name, table in all_pools.groupby("pool"):
        corr = table["qps_norm"].corr(table["gpu_count"])
        print(
            f"  {name}  hours={len(table):<4} "
            f"avg GPUs={table['gpu_count'].mean():6.1f}  "
            f"GPU range={table['gpu_count'].min():.0f}-{table['gpu_count'].max():.0f}  "
            f"traffic/GPU correlation={corr:.2f}"
        )


if __name__ == "__main__":
    main()