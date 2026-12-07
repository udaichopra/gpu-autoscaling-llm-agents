"""
Step 3c: picks the main demand forecaster, using validation loss ONLY.

Candidates are the LSTM (learning rate 0.01), the linear lag model and the
16-unit MLP lag model. The one with the lowest validation MSE on targets 60-71,
averaged over leads 1, 2 and 3, becomes the forecaster for every later step.
One forecaster for all leads keeps the lead-time comparison clean. Calibration
and test hours are never used for this choice; they are only reported.

The choice is written in configs/experiment.json ("forecaster" -> "chosen").
This script recomputes it and stops if the two ever disagree.

Run from the project root (after forecast_lstm.py and forecast_lag.py):
    python scripts/choose_forecaster.py

Outputs:
    data/processed/forecasts.csv        chosen model, targets 72-167 (used by later steps)
    data/processed/forecasts_naive.csv  seasonal naive in the same format (robustness check)
    results/forecast_mae.csv            validation MSE and calibration/test MAE of every model
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import pandas as pd

from src.common import ROOT, check_lead_time, load_config, load_pools
from src.forecasting import scale_demand

COLUMNS = ["pool", "target_hour", "lead", "forecast_demand", "actual_demand", "abs_error"]


def naive_forecasts(pools, cfg, first_target):
    """Same hour yesterday, which is already known at decision time s - h."""
    period = cfg["forecaster"]["seasonal_period"]
    actual = pools.set_index(["pool", "hour"])["demand"]
    rows = []
    for lead in cfg["leads"]:
        for pool in sorted(cfg["pools"]):
            for s in range(first_target, cfg["hours"]["last"] + 1):
                check_lead_time(s, lead, s - period, "seasonal naive")
                f, a = actual[(pool, s - period)], actual[(pool, s)]
                rows.append({"model": "seasonal_naive", "pool": pool, "target_hour": s, "lead": lead,
                             "forecast_demand": f, "actual_demand": a, "abs_error": abs(f - a)})
    return pd.DataFrame(rows)


def validation_mse(forecasts, stats, cfg):
    """Validation MSE in scaled units, for models that weren't trained (naive)."""
    lo, hi = cfg["hours"]["lstm_validation"]
    v = forecasts[(forecasts["target_hour"] >= lo) & (forecasts["target_hour"] <= hi)]
    std = v["pool"].map(lambda p: stats[p][1])
    return (((v["forecast_demand"] - v["actual_demand"]) / std) ** 2).groupby(v["lead"]).mean()


def mae_table(forecasts, val_mse, chosen, cfg):
    periods = {"calibration": cfg["hours"]["calibration"], "test": cfg["hours"]["test"]}
    rows = []
    for (model, lead), g in forecasts.groupby(["model", "lead"]):
        for pool, gp in list(g.groupby("pool")) + [("all pools", g)]:
            row = {"model": model, "lead": lead, "pool": pool,
                   "validation_mse": val_mse.get((model, lead)) if pool == "all pools" else None}
            for name, (lo, hi) in periods.items():
                part = gp[(gp["target_hour"] >= lo) & (gp["target_hour"] <= hi)]
                row[f"{name}_mae"] = part["abs_error"].mean()
            row["chosen"] = model == chosen
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    pools = load_pools(cfg)
    _, stats = scale_demand(pools, cfg)

    # 1. Choose on validation loss only
    training = pd.concat([
        pd.read_csv(ROOT / "results/lstm_training.csv"),
        pd.read_csv(ROOT / "results/lag_training.csv"),
    ])
    per_lead = training.pivot(index="model", columns="lead", values="best_val_mse")
    per_lead["mean_over_leads"] = per_lead[cfg["leads"]].mean(axis=1)
    candidates = per_lead.loc[cfg["forecaster"]["candidates"]]
    chosen = candidates["mean_over_leads"].idxmin()

    print("Validation MSE (scaled demand, targets 60-71) - the ONLY thing used to choose:")
    print(per_lead.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nChosen forecaster: {chosen} (lowest mean validation MSE among {list(candidates.index)})")

    in_config = cfg["forecaster"]["chosen"]
    if in_config is None:
        print('\nconfigs/experiment.json has no choice yet: set "forecaster" -> "chosen" to', repr(chosen))
        sys.exit(1)
    assert in_config == chosen, f"config says {in_config} but validation now picks {chosen}"

    # 2. Report every model next to seasonal naive (nothing below affects the choice)
    first_target = cfg["hours"]["lstm_validation"][0]
    naive = naive_forecasts(pools, cfg, first_target)
    forecasts = pd.concat([
        pd.read_csv(ROOT / "data/processed/forecasts_lstm.csv"),
        pd.read_csv(ROOT / "data/processed/forecasts_lag.csv"),
        naive,
    ], ignore_index=True)

    val_mse = {(m, l): v for (m, l), v in training.set_index(["model", "lead"])["best_val_mse"].items()}
    val_mse.update({("seasonal_naive", l): v for l, v in validation_mse(naive, stats, cfg).items()})

    table = mae_table(forecasts, val_mse, chosen, cfg)
    table.to_csv(ROOT / "results/forecast_mae.csv", index=False)

    # 3. Save the forecasts later steps use
    cal_start = cfg["hours"]["calibration"][0]
    main_fc = forecasts[(forecasts["model"] == chosen) & (forecasts["target_hour"] >= cal_start)]
    main_fc[COLUMNS].to_csv(ROOT / "data/processed/forecasts.csv", index=False)
    naive_fc = naive[naive["target_hour"] >= cal_start]
    naive_fc[COLUMNS].to_csv(ROOT / "data/processed/forecasts_naive.csv", index=False)

    # Short readable summary
    overall = table[table["pool"] == "all pools"]
    pd.set_option("display.width", 200)
    print("\nAll pools (MAE in demand units):")
    print(overall.pivot(index="model", columns="lead", values=["calibration_mae", "test_mae"])
          .to_string(float_format=lambda x: f"{x:.1f}"))

    per_pool = table[table["pool"] != "all pools"].set_index(["lead", "pool", "model"])
    print("\nPools where each model beats seasonal naive (calibration / test):")
    for model in ["lstm_spec", "lstm", "lag_linear", "lag_mlp"]:
        parts = []
        for lead in cfg["leads"]:
            wins = [
                sum(per_pool.loc[(lead, p, model), f"{c}_mae"] < per_pool.loc[(lead, p, "seasonal_naive"), f"{c}_mae"]
                    for p in cfg["pools"])
                for c in ["calibration", "test"]
            ]
            parts.append(f"lead {lead}: {wins[0]}/5, {wins[1]}/5")
        print(f"  {model:11s} " + " | ".join(parts))

    print(f"\nSaved data/processed/forecasts.csv ({len(main_fc)} rows, model {chosen}), "
          f"data/processed/forecasts_naive.csv, results/forecast_mae.csv")


if __name__ == "__main__":
    main()
