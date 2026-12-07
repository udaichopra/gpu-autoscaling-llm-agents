"""
Step 10: figures for the report, made from results/final_results*.csv
(and results/rq3_hourly_costs.csv for figure d).

  fig_a_lead1_bars.png     shortfall hours and total GPU-hours for every method (lead 1)
  fig_b_tradeoff.png       total GPU-hours vs shortfall hours, one point per method (lead 1)
  fig_c_cost_vs_lead.png   cost at leads 1, 2, 3 for the lead-time methods
  fig_d_cost_per_day.png   RQ3: cost per test day and cumulative cost over the test hours,
                           llm_agent vs llm_agent_learning (lead 1)

Run from the project root:
    python scripts/plot_results.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import matplotlib

matplotlib.use("Agg")  # no window, just files
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from src.common import ROOT

FIG_DIR = ROOT / "results/figures"
DPI = 150

# Colours from a colour-blind-checked palette, used in a fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
TEXT, MUTED, GRID, REFERENCE = "#191919", "#666666", "#e5e5e5", "#9c9c9c"

FAMILIES = [
    ("Simple baselines", BLUE, ["hindsight", "reactive", "buffer", "yesterday", "alibaba"]),
    ("Forecast-based, no LLM", ORANGE, ["point_forecast", "fixed_margin", "conformal_upper", "conformal_reactive",
                                        "fixed_margin_naive", "conformal_upper_naive"]),
    ("LLM agents", AQUA, ["llm_agent", "llm_agent_learning"]),
]
# Colours stay in the checked order; the learning agent gets aqua like the LLM family elsewhere
LEAD_METHODS = [  # (method, colour, marker)
    ("reactive", BLUE, "o"), ("point_forecast", ORANGE, "s"), ("llm_agent_learning", AQUA, "P"),
    ("conformal_upper", YELLOW, "D"), ("conformal_reactive", MAGENTA, "v"), ("fixed_margin", GREEN, "^"),
    ("buffer", VIOLET, "X"),
]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})


def method_order(available):
    """Methods grouped by family, keeping only those that have results."""
    rows = []
    for family, colour, methods in FAMILIES:
        rows += [(m, family, colour) for m in methods if m in available]
    return rows


def fig_a(lead1):
    order = method_order(set(lead1.index))[::-1]  # barh draws bottom-up
    names = [m for m, _, _ in order]
    colours = [c for _, _, c in order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(names) + 1.6), sharey=True)
    for ax, col, title in [(axes[0], "shortfall_hours", "Hours with too few GPUs (out of 360)"),
                           (axes[1], "total_gpu_hours", "Total GPU-hours used")]:
        values = lead1.loc[names, col]
        ax.barh(names, values, color=colours, height=0.7, edgecolor="white", linewidth=2)
        for y, v in enumerate(values):
            ax.text(v, y, f" {v:,.0f}", va="center", fontsize=8.5, color=MUTED)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlim(0, values.max() * 1.15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in FAMILIES]
    fig.legend(handles, [f for f, _, _ in FAMILIES], loc="lower center", ncol=3, frameon=False)
    fig.suptitle("All methods at lead 1 (test hours 96-167, 5 pools)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig_b(lead1):
    order = method_order(set(lead1.index))
    fig, ax = plt.subplots(figsize=(10, 6.5))
    span = lead1["total_gpu_hours"].max() - lead1["total_gpu_hours"].min()

    # Points that sit on top of each other share one label
    groups = []
    for m, _, colour in order:
        x, y = lead1.at[m, "total_gpu_hours"], lead1.at[m, "shortfall_hours"]
        ax.scatter(x, y, s=60, color=colour, edgecolor="white", linewidth=1.5, zorder=3)
        for g in groups:
            if abs(g["x"] - x) < 0.01 * span and abs(g["y"] - y) <= 1:
                g["names"].append(m)
                break
        else:
            groups.append({"x": x, "y": y, "names": [m]})
    ax.set_xlabel("Total GPU-hours used (lower is cheaper)")
    ax.set_ylabel("Hours with too few GPUs (lower is safer)")
    ax.set_title("Cost vs safety trade-off at lead 1 (bottom-left is best)", loc="left", fontsize=12)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8) for _, c, _ in FAMILIES]
    ax.legend(handles, [f for f, _, _ in FAMILIES], frameon=False, loc="upper right")
    ax.margins(x=0.08, y=0.08)
    fig.tight_layout()
    fig.canvas.draw()  # fixes the axis scale so label positions can be measured
    place_labels(fig, ax, [(" / ".join(g["names"]), g["x"], g["y"]) for g in groups])
    return fig


def text_box(label, renderer):
    """Screen box of a label's text only (an annotation's own box also covers its leader line)."""
    label.update_positions(renderer)
    return Text.get_window_extent(label, renderer)


def place_labels(fig, ax, points):
    """Label each point, trying a few positions around it until the label
    doesn't overlap one already placed (points are labelled left to right)."""
    offsets = [(10, 6), (10, -8), (-10, 6), (-10, -8), (25, 22), (25, -24), (-25, 22), (-25, -24), (45, 40), (45, -42)]
    renderer = fig.canvas.get_renderer()
    # The dots themselves are obstacles too
    placed = []
    for _, x, y in points:
        px, py = ax.transData.transform((x, y))
        placed.append(Bbox.from_bounds(px - 8, py - 8, 16, 16))
    # A thin leader line ties every label to its own dot, so a label pushed away is never misread
    leader = dict(arrowstyle="-", color=MUTED, linewidth=0.6, shrinkA=1, shrinkB=5)
    for text, x, y in sorted(points, key=lambda p: (p[1], p[2])):
        for dx, dy in offsets:
            label = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                                color=TEXT, ha="left" if dx > 0 else "right", va="center", arrowprops=leader)
            box = text_box(label, renderer).expanded(1.05, 1.2)
            if not any(box.overlaps(other) for other in placed):
                placed.append(box)
                break
            label.remove()
        else:  # nothing free: keep the first position
            label = ax.annotate(text, (x, y), xytext=offsets[0], textcoords="offset points", fontsize=8.5,
                                color=TEXT, va="center", arrowprops=leader)
            placed.append(text_box(label, renderer))


def spread_labels(values, min_gap):
    """Nudge end-of-line labels apart so they don't overlap."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for prev, cur in zip(order, order[1:]):
        if placed[cur] - placed[prev] < min_gap:
            placed[cur] = placed[prev] + min_gap
    return placed


def fig_c(results):
    fig, ax = plt.subplots(figsize=(9, 6))
    ends, labels = [], []
    for method, colour, marker in LEAD_METHODS:
        rows = results[results["method"] == method].sort_values("lead")
        if rows.empty:
            continue
        ax.plot(rows["lead"], rows["cost"], color=colour, marker=marker, linewidth=2, markersize=8,
                markeredgecolor="white", label=method)
        ends.append(rows["cost"].iloc[-1])
        labels.append((method, rows["lead"].iloc[-1]))

    top = max(ends)
    for (method, lead), y in zip(labels, spread_labels(ends, 0.035 * top)):
        ax.annotate(method, (lead, y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xticks([1, 2, 3])
    ax.set_xlim(0.8, 3.9)
    ax.set_xlabel("Lead time (hours ahead the decision is made)")
    ax.set_ylabel("Cost = 5 x short GPU-hours + 1 x idle GPU-hours")
    ax.set_title("Cost vs decision lead time (lower is better)", loc="left", fontsize=12)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)
    fig.tight_layout()
    return fig


def fig_d(by_day, hourly):
    lead1 = by_day[by_day["lead"] == 1]
    series = [("llm_agent", BLUE, "llm_agent (no learning)"), ("llm_agent_learning", AQUA, "llm_agent_learning"),
              ("conformal_upper", REFERENCE, "conformal_upper (no LLM, reference)")]
    series = [s for s in series if s[0] in set(lead1["method"])]

    fig, (ax, cum_ax) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
    width = 0.8 / len(series)
    for i, (method, colour, label) in enumerate(series):
        rows = lead1[lead1["method"] == method].sort_values("day")
        xs = rows["day"] + (i - (len(series) - 1) / 2) * width
        ax.bar(xs, rows["cost"], width=width, color=colour, edgecolor="white", linewidth=2, label=label)
        for x, v in zip(xs, rows["cost"]):
            ax.text(x, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Day 1\n(hours 96-119)", "Day 2\n(hours 120-143)", "Day 3\n(hours 144-167)"])
    ax.set_ylabel("Cost = 5 x short GPU-hours + 1 x idle GPU-hours")
    ax.set_title("Cost per test day at lead 1", loc="left", fontsize=12)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)

    # Right: running total of cost over the 72 test hours (all 5 pools added up)
    by_hour = hourly.groupby("hour")[["cost_llm_agent", "cost_llm_agent_learning"]].sum().cumsum()
    for method, colour in [("llm_agent", BLUE), ("llm_agent_learning", AQUA)]:
        values = by_hour[f"cost_{method}"]
        cum_ax.plot(by_hour.index, values, color=colour, linewidth=2)
        cum_ax.annotate(f"{method}\n{values.iloc[-1]:,.0f}", (by_hour.index[-1], values.iloc[-1]),
                        xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    top = by_hour.values.max()
    for boundary in (119.5, 143.5):  # between the test days
        cum_ax.axvline(boundary, color=MUTED, linewidth=1, linestyle=":", zorder=0)
    for day, (lo, hi) in enumerate([(96, 119), (120, 143), (144, 167)], start=1):
        cum_ax.text((lo + hi) / 2, top * 1.04, f"Day {day}", ha="center", fontsize=9, color=MUTED)
    cum_ax.set_xlim(95, 180)
    cum_ax.set_ylim(0, top * 1.1)
    cum_ax.set_xlabel("Test hour")
    cum_ax.set_ylabel("Cumulative cost (all 5 pools)")
    cum_ax.set_title("Cumulative cost over the test hours at lead 1", loc="left", fontsize=12)
    cum_ax.grid(color=GRID)
    cum_ax.set_axisbelow(True)

    # One legend for both panels (the grey reference bar is only on the left)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in series]
    fig.legend(handles, [label for _, _, label in series], loc="lower center", ncol=len(series), frameon=False)
    fig.suptitle("RQ3: does learning from outcomes lower the agent's cost over time?", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def main():
    results = pd.read_csv(ROOT / "results/final_results.csv")
    by_day = pd.read_csv(ROOT / "results/final_results_by_day.csv")
    lead1 = results[results["lead"] == 1].set_index("method")

    figures = {
        "fig_a_lead1_bars.png": fig_a(lead1),
        "fig_b_tradeoff.png": fig_b(lead1),
        "fig_c_cost_vs_lead.png": fig_c(results),
    }
    hourly_path = ROOT / "results/rq3_hourly_costs.csv"
    if {"llm_agent", "llm_agent_learning"} <= set(by_day["method"]) and hourly_path.exists():
        figures["fig_d_cost_per_day.png"] = fig_d(by_day, pd.read_csv(hourly_path))
    else:
        print("skipping fig_d: agent results not scored yet (run build_results.py and rq3_evaluation.py)")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(FIG_DIR / name, dpi=DPI)
        plt.close(fig)
        print(f"Saved results/figures/{name}")


if __name__ == "__main__":
    main()
