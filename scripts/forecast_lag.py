"""
Step 3b: lag-feature demand forecasters (PyTorch).

A much simpler alternative to the LSTM. To forecast hour s it only gets the
demand at the same hour yesterday (s-24), the latest known demand (s-h), the
hour of day of s and which pool it is. Because "same hour yesterday" is given
directly, the model can learn "yesterday plus a small correction", which suits
the short training period better than learning the daily cycle from scratch.

Two versions, trained exactly like the LSTM (same scaling, targets, seed,
learning rate and early stopping):
  lag_linear  a single linear layer
  lag_mlp     one hidden layer with 16 units

Run from the project root:
    python scripts/forecast_lag.py

Outputs:
    data/processed/forecasts_lag.csv   forecasts for targets 60-167, both versions
    results/lag_training.csv           epochs and best validation loss per lead
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import pandas as pd

from src.common import ROOT, load_config, load_pools, set_seed
from src.forecasting import (
    forecast_rows, lag_model, lag_samples, make_deterministic, scale_demand, train_with_early_stopping,
)


def main():
    started = time.time()
    cfg = load_config()
    set_seed(cfg["seed"])
    make_deterministic(cfg["seed"])

    pools = load_pools(cfg)
    pool_names = sorted(cfg["pools"])
    scaled, stats = scale_demand(pools, cfg)
    actual = pools.set_index(["pool", "hour"])["demand"]
    period = cfg["forecaster"]["seasonal_period"]
    lr = cfg["training"]["learning_rate"]
    first_target = cfg["hours"]["lstm_validation"][0]

    versions = {"lag_linear": 0, "lag_mlp": cfg["lag_model"]["mlp_hidden"]}

    forecasts, history = [], []
    for name, hidden in versions.items():
        for lead in cfg["leads"]:
            X, y, keys = lag_samples(scaled, pool_names, lead, period)
            model, info = train_with_early_stopping(lambda: lag_model(X.shape[1], hidden), X, y, keys, cfg, lr)
            print(f"{name} lead {lead}: stopped at epoch {info['epochs_run']}, "
                  f"best epoch {info['best_epoch']}, best val MSE {info['best_val_mse']:.4f}")
            history.append({"model": name, "lead": lead, **info})
            forecasts.append(forecast_rows(model, X, keys, stats, actual, first_target, lead, name))

    out = ROOT / "data/processed/forecasts_lag.csv"
    pd.concat(forecasts, ignore_index=True).to_csv(out, index=False)
    pd.DataFrame(history).to_csv(ROOT / "results/lag_training.csv", index=False)
    print(f"Saved {out.relative_to(ROOT)} and results/lag_training.csv ({time.time() - started:.1f} s)")


if __name__ == "__main__":
    main()
