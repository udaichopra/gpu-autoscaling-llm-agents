"""
Step 4: uncertainty ranges around the demand forecast.

Two kinds of range, per pool and lead:

Fixed range: look at how wrong the forecaster was on the calibration hours and
take the 90th percentile of those errors. That margin is added around every
test forecast and never changes.

Adaptive range (adaptive conformal inference, Gibbs and Candes 2021): the margin
is a quantile of all errors seen so far, and the quantile level moves after
every outcome. If the actual demand went above the range, alpha drops so the
next range is wider; if it stayed inside, alpha creeps up and the range narrows.
Aim: about 90% of hours inside the range.

Lead-time rule: the range for target t is built at hour t-h, so it only uses
errors of targets <= t-h. That is why the calibration window is targets 72 to
96-h (for lead 3 the errors of targets 94 and 95 aren't known yet at hour 93);
those later errors join the known set as they're revealed.

Run from the project root:
    python scripts/uncertainty.py

Outputs:
    data/processed/ranges.csv         ranges around the chosen forecaster
    data/processed/ranges_naive.csv   same for seasonal naive (robustness check)
    results/range_coverage.csv        test coverage and average margin, fixed vs adaptive
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import numpy as np
import pandas as pd

from src.common import ROOT, check_lead_time, load_config, set_seed, test_hours


def known_quantile(errors, level):
    if level >= 1:
        return max(errors)
    if level <= 0:
        return 0.0
    return float(np.quantile(errors, level))


def ranges_for_pool(g, lead, cfg):
    """g: forecasts of one pool and lead, indexed by target_hour."""
    u = cfg["uncertainty"]
    test = test_hours(cfg)
    cal_first = cfg["hours"]["calibration"][0]
    cal_last = test[0] - lead  # last target whose actual is known at the first decision
    check_lead_time(test[0], lead, cal_last, "calibration window")

    cal_errors = g.loc[cal_first:cal_last, "abs_error"].tolist()
    q_fixed = float(np.percentile(cal_errors, u["margin_percentile"]))

    known = list(cal_errors)
    last_revealed = cal_last
    alpha = u["alpha_start"]
    q_used = {}  # margin used for each test target, needed when its outcome comes in

    rows = []
    for t in test:
        # Reveal outcomes in time order, up to the decision hour t - lead
        for s in range(last_revealed + 1, t - lead + 1):
            if s in q_used:  # only test targets had an adaptive range to score
                missed = g.at[s, "actual_demand"] > g.at[s, "forecast_demand"] + q_used[s]
                alpha = alpha + u["gamma"] * (u["alpha_target"] - int(missed))
                alpha = min(max(alpha, u["alpha_min"]), u["alpha_max"])
            known.append(g.at[s, "abs_error"])
            last_revealed = s
        check_lead_time(t, lead, last_revealed, "adaptive range")

        q_t = known_quantile(known, 1 - alpha)
        q_used[t] = q_t
        f = g.at[t, "forecast_demand"]
        rows.append({
            "target_hour": t,
            "forecast_demand": f,
            "fixed_lower": max(0.0, f - q_fixed),
            "fixed_upper": f + q_fixed,
            "adaptive_lower": max(0.0, f - q_t),
            "adaptive_upper": f + q_t,
            "alpha_t": alpha,
        })
    return pd.DataFrame(rows)


def build_ranges(forecasts, cfg):
    parts = []
    for (pool, lead), g in forecasts.groupby(["pool", "lead"]):
        r = ranges_for_pool(g.set_index("target_hour").sort_index(), lead, cfg)
        r.insert(0, "pool", pool)
        r.insert(2, "lead", lead)
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def coverage(ranges, forecasts, name):
    df = ranges.merge(forecasts[["pool", "target_hour", "lead", "actual_demand"]], on=["pool", "target_hour", "lead"])
    rows = []
    for lead, g in df.groupby("lead"):
        for pool, gp in list(g.groupby("pool")) + [("all pools", g)]:
            rows.append({
                "forecaster": name, "lead": lead, "pool": pool,
                "fixed_coverage": (gp["actual_demand"] <= gp["fixed_upper"]).mean(),
                "adaptive_coverage": (gp["actual_demand"] <= gp["adaptive_upper"]).mean(),
                # Coverage alone can be bought with a huge range, so report the margin too
                "fixed_avg_margin": (gp["fixed_upper"] - gp["forecast_demand"]).mean(),
                "adaptive_avg_margin": (gp["adaptive_upper"] - gp["forecast_demand"]).mean(),
            })
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    columns = ["pool", "target_hour", "lead", "forecast_demand", "fixed_lower", "fixed_upper",
               "adaptive_lower", "adaptive_upper", "alpha_t"]

    tables = []
    for name, src, dst in [
        (cfg["forecaster"]["chosen"], "forecasts.csv", "ranges.csv"),
        ("seasonal_naive", "forecasts_naive.csv", "ranges_naive.csv"),
    ]:
        forecasts = pd.read_csv(ROOT / "data/processed" / src)
        ranges = build_ranges(forecasts, cfg)
        ranges[columns].to_csv(ROOT / "data/processed" / dst, index=False)
        tables.append(coverage(ranges, forecasts, name))
        print(f"Saved data/processed/{dst} ({len(ranges)} rows)")

    cov = pd.concat(tables, ignore_index=True)
    cov.to_csv(ROOT / "results/range_coverage.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nTest coverage (share of hours with actual demand <= upper), target {1 - cfg['uncertainty']['alpha_target']:.0%}")
    print(cov.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nSaved results/range_coverage.csv")


if __name__ == "__main__":
    main()
