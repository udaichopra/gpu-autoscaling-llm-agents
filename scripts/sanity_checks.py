"""
Quick sanity checks before (and after) the long agent runs:

1. No peeking: rebuilds every forecast input, range, baseline and agent prompt
   in memory and counts how many lead-time checks ran. Any leak would stop the
   script with an assertion error. The agent part uses a stand-in "model" that
   always picks the top of the range, so no LLM is needed.
2. forecasts.csv and ranges.csv: row counts, no NaN, nothing negative.
3. hindsight has 0 shortfall and 0 idle, alibaba has 0 shortfall (lead 1).
4. One worked example showing GPUs = ceil(value / capacity).

Run from the project root:
    python scripts/sanity_checks.py
"""

import json
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))             # src/
sys.path.insert(0, str(ROOT_DIR / "scripts"))  # reuse the step scripts' functions

import pandas as pd

import agent
import choose_forecaster
import uncertainty
from src.common import LEAD_CHECKS_PASSED, ROOT, load_config, load_pools, test_hours
from src.forecasting import lag_samples, lstm_samples, scale_demand
from src.methods import existing_baselines, forecast_methods, reactive

failures = []


def check(ok, message):
    print(f"  {'PASS' if ok else 'FAIL'}  {message}")
    if not ok:
        failures.append(message)


class TopOfRange:
    """Stand-in for the LLM: always answers with the top of the shown range."""

    def chat(self, model, messages, format, options):
        if format == "json":
            top = messages[1]["content"].split("Uncertainty range in GPUs: ")[1].split(" to ")[1].split("\n")[0]
            return {"message": {"content": json.dumps({"gpus": int(top), "reason": "top of range"})}}
        return {"message": {"content": "Stand-in lesson."}}


def main():
    cfg = load_config()
    pools = load_pools(cfg)
    names = sorted(cfg["pools"])

    print("1. No-peeking checks (rebuilding every input in memory)")
    scaled, _ = scale_demand(pools, cfg)
    for lead in cfg["leads"]:
        lstm_samples(scaled, names, lead, cfg["lstm"]["window"])
        lag_samples(scaled, names, lead, cfg["forecaster"]["seasonal_period"])
        reactive(pools, lead)
    existing_baselines(pools, cfg)
    choose_forecaster.naive_forecasts(pools, cfg, cfg["hours"]["lstm_validation"][0])
    for f in ["forecasts.csv", "forecasts_naive.csv"]:
        uncertainty.build_ranges(pd.read_csv(ROOT / "data/processed" / f), cfg)

    ranges = pd.read_csv(ROOT / "data/processed/ranges.csv")
    for mode, lead in [("nolearn", 1), ("learning", 1), ("learning", 2), ("learning", 3)]:
        for pool in names:
            agent.run_pool(TopOfRange(), cfg, pools, ranges, pool, lead, mode, test_hours(cfg), [])

    for what, n in sorted(LEAD_CHECKS_PASSED.items()):
        print(f"  PASS  {what}: {n} checks")
    expected_labels = {"LSTM input", "lag input", "reactive", "seasonal naive", "calibration window",
                       "adaptive range", "needed history", "previous decision", "memory", "lessons"}
    check(expected_labels <= set(LEAD_CHECKS_PASSED), "every kind of lead-time check ran at least once")
    print("  note: capacity (hours 0-95) is treated as a known hardware number and is not lead-checked")

    print("\n2. Forecast and range files")
    expected_rows = {
        "forecasts.csv": len(names) * len(range(cfg["hours"]["calibration"][0], cfg["hours"]["last"] + 1)) * len(cfg["leads"]),
        "forecasts_naive.csv": None,
        "ranges.csv": len(names) * len(test_hours(cfg)) * len(cfg["leads"]),
        "ranges_naive.csv": None,
    }
    expected_rows["forecasts_naive.csv"] = expected_rows["forecasts.csv"]
    expected_rows["ranges_naive.csv"] = expected_rows["ranges.csv"]
    for f, n in expected_rows.items():
        df = pd.read_csv(ROOT / "data/processed" / f)
        value_cols = [c for c in df.columns if c.startswith(("forecast", "fixed", "adaptive", "actual"))]
        check(len(df) == n, f"{f}: {len(df)} rows (expected {n})")
        check(int(df.isna().sum().sum()) == 0, f"{f}: {int(df.isna().sum().sum())} NaN values")
        check(int((df[value_cols] < 0).sum().sum()) == 0,
              f"{f}: {int((df[value_cols] < 0).sum().sum())} negative values in {value_cols}")

    print("\n3. Reference methods (lead 1, capacity factor 1.0)")
    res = pd.read_csv(ROOT / "results/final_results.csv").set_index(["method", "lead"])
    h, a = res.loc[("hindsight", 1)], res.loc[("alibaba", 1)]
    check(h["shortfall_hours"] == 0 and h["shortfall_gpu_hours"] == 0 and h["idle_gpu_hours"] == 0,
          f"hindsight: shortfall_hours {h['shortfall_hours']}, shortfall_gpu_hours {h['shortfall_gpu_hours']}, "
          f"idle_gpu_hours {h['idle_gpu_hours']}")
    check(a["shortfall_hours"] == 0 and a["shortfall_gpu_hours"] == 0,
          f"alibaba: shortfall_hours {a['shortfall_hours']}, shortfall_gpu_hours {a['shortfall_gpu_hours']}")

    print("\n4. Worked example: GPUs = ceil(value / capacity)")
    pool, hour, lead = "6eeb548f_a4c9b5cf", 96, 1
    row = ranges[(ranges["pool"] == pool) & (ranges["target_hour"] == hour) & (ranges["lead"] == lead)].iloc[0]
    capacity = pools[pools["pool"] == pool]["capacity"].iloc[0]
    methods = forecast_methods(ranges, pools, cfg, lead)
    for name, column in [("point_forecast", "forecast_demand"), ("fixed_margin", "fixed_upper"),
                         ("conformal_upper", "adaptive_upper")]:
        alloc = methods[name]
        got = int(alloc[(alloc["pool"] == pool) & (alloc["hour"] == hour)]["gpus"].iloc[0])
        by_hand = math.ceil(row[column] / capacity)
        by_hand_clipped = min(max(by_hand, cfg["min_gpus"]), cfg["pools"][pool]["max_gpus"])
        check(got == by_hand_clipped,
              f"{name} {pool} hour {hour}: ceil({row[column]:.3f} / {capacity:.6f}) = ceil({row[column] / capacity:.3f}) "
              f"= {by_hand} -> within [1, {cfg['pools'][pool]['max_gpus']}] = {by_hand_clipped}; method gives {got}")

    print("\nOVERALL:", "PASS" if not failures else f"FAIL ({len(failures)} problems)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
