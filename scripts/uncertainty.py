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
    results/range_coverage.csv        test-hour coverage, fixed vs adaptive, per pool and lead:
                                      upper-bound coverage (actual <= upper), two-sided coverage
                                      (lower <= actual <= upper), share below the lower bound,
                                      forecast bias (share of hours with actual above / below
                                      the forecast, on test hours and on calibration hours),
                                      average margin, and how often alpha sat at its limits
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


def coverage(ranges, forecasts, cfg, name):
    """Reporting only: nothing here changes the ranges.

    The conformal update only counts misses above the upper bound, so the main
    coverage number is upper-bound coverage. The agents are shown the whole
    range (low to high), so two-sided coverage is reported too."""
    u = cfg["uncertainty"]
    cal_first = cfg["hours"]["calibration"][0]
    test_first = test_hours(cfg)[0]
    df = ranges.merge(forecasts[["pool", "target_hour", "lead", "actual_demand"]], on=["pool", "target_hour", "lead"])
    rows = []
    for lead, g in df.groupby("lead"):
        for pool, gp in list(g.groupby("pool")) + [("all pools", g)]:
            actual = gp["actual_demand"]
            # Calibration targets 72 to 96-h: the hours the fixed margin was sized on
            f = forecasts[(forecasts["lead"] == lead) & (forecasts["target_hour"] >= cal_first) &
                          (forecasts["target_hour"] <= test_first - lead)]
            if pool != "all pools":
                f = f[f["pool"] == pool]
            row = {"forecaster": name, "lead": lead, "pool": pool, "hours": len(gp),
                   "test_share_actual_above_forecast": (actual > gp["forecast_demand"]).mean(),
                   "test_share_actual_below_forecast": (actual < gp["forecast_demand"]).mean(),
                   "calibration_share_actual_above_forecast": (f["actual_demand"] > f["forecast_demand"]).mean(),
                   "calibration_share_actual_below_forecast": (f["actual_demand"] < f["forecast_demand"]).mean()}
            for kind in ["fixed", "adaptive"]:
                lower, upper = gp[f"{kind}_lower"], gp[f"{kind}_upper"]
                row[f"{kind}_upper_coverage"] = (actual <= upper).mean()
                row[f"{kind}_two_sided_coverage"] = ((actual >= lower) & (actual <= upper)).mean()
                row[f"{kind}_below_lower"] = (actual < lower).mean()
                # Coverage alone can be bought with a huge range, so report the margin too
                row[f"{kind}_avg_margin"] = (upper - gp["forecast_demand"]).mean()
            row["alpha_min_seen"] = gp["alpha_t"].min()
            row["alpha_max_seen"] = gp["alpha_t"].max()
            row["hours_alpha_at_min"] = int((gp["alpha_t"] <= u["alpha_min"]).sum())
            row["hours_alpha_at_max"] = int((gp["alpha_t"] >= u["alpha_max"]).sum())
            rows.append(row)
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
        tables.append(coverage(ranges, forecasts, cfg, name))
        print(f"Saved data/processed/{dst} ({len(ranges)} rows)")

    cov = pd.concat(tables, ignore_index=True)
    cov.to_csv(ROOT / "results/range_coverage.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nTest coverage, target {1 - cfg['uncertainty']['alpha_target']:.0%} (upper = actual <= upper bound; "
          "two_sided = lower <= actual <= upper)")
    print(cov.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nSaved results/range_coverage.csv")


if __name__ == "__main__":
    main()
