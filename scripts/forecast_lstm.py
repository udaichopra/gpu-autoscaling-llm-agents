"""
Step 3a: LSTM demand forecaster (PyTorch).

For each lead time h (1, 2, 3 hours) I train one small LSTM shared by all five
pools. To forecast hour s it looks at the 24 demand values that were known when
the decision had to be made (hours s-h-23 to s-h), plus the hour of day of s
and which pool it is. It's trained once on early hours and never retrained, so
later forecasts are honest out-of-sample guesses.

Two versions are trained and both are kept:
  lstm_spec  learning rate 0.001, the original Step 3 setting (reported only)
  lstm       learning rate 0.01, a candidate for the main forecaster

Run from the project root:
    python scripts/forecast_lstm.py

Outputs:
    data/processed/forecasts_lstm.csv   forecasts for targets 60-167, both versions
    results/lstm_training.csv           epochs and best validation loss per lead
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import pandas as pd

from src.common import ROOT, load_config, load_pools, set_seed
from src.forecasting import (
    LSTMForecaster, forecast_rows, lstm_samples, make_deterministic, scale_demand, train_with_early_stopping,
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
    lc = cfg["lstm"]
    first_target = cfg["hours"]["lstm_validation"][0]  # keep validation forecasts too

    versions = {"lstm_spec": lc["spec_learning_rate"], "lstm": cfg["training"]["learning_rate"]}

    forecasts, history = [], []
    for name, lr in versions.items():
        for lead in cfg["leads"]:
            X, y, keys = lstm_samples(scaled, pool_names, lead, lc["window"])
            model, info = train_with_early_stopping(
                lambda: LSTMForecaster(X.shape[2], lc["hidden_size"], lc["num_layers"]), X, y, keys, cfg, lr
            )
            print(f"{name} lead {lead}: stopped at epoch {info['epochs_run']}, "
                  f"best epoch {info['best_epoch']}, best val MSE {info['best_val_mse']:.4f}")
            history.append({"model": name, "lead": lead, **info})
            # Not retrained: later targets are just fed the real past demand up to s - lead
            forecasts.append(forecast_rows(model, X, keys, stats, actual, first_target, lead, name))

    out = ROOT / "data/processed/forecasts_lstm.csv"
    pd.concat(forecasts, ignore_index=True).to_csv(out, index=False)
    pd.DataFrame(history).to_csv(ROOT / "results/lstm_training.csv", index=False)
    print(f"Saved {out.relative_to(ROOT)} and results/lstm_training.csv ({time.time() - started:.1f} s)")


if __name__ == "__main__":
    main()
