"""
Step 3: LSTM demand forecaster (PyTorch).

For each lead time h (1, 2, 3 hours) I train one small LSTM shared by all five
pools. To forecast hour s it looks at the 24 demand values that were known when
the decision had to be made (hours s-h-23 to s-h), plus the hour of day of s
and which pool it is. It's trained once on early hours and never retrained, so
later forecasts are honest out-of-sample guesses.

A seasonal naive forecast (same hour yesterday) is computed alongside as a
reference: if the LSTM can't beat that, it isn't worth much.

Run from the project root:
    python scripts/forecast_lstm.py

Outputs:
    data/processed/forecasts.csv   pool, target_hour, lead, forecast_demand, actual_demand, abs_error
    results/forecast_mae.csv       MAE per pool and lead, LSTM vs seasonal naive
    results/lstm_training.csv      epochs and best validation loss per lead
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.common import ROOT, check_lead_time, load_config, load_pools, set_seed


class LSTMForecaster(nn.Module):
    """One LSTM layer, then a linear layer on the last hidden state."""

    def __init__(self, n_features, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        steps, _ = self.lstm(x)
        return self.out(steps[:, -1]).squeeze(-1)


def scale_demand(pools, cfg):
    """Scale each pool's demand with the mean and std of hours 0-71 only."""
    lo, hi = cfg["hours"]["lstm_scaler"]
    stats = {}
    scaled = {}
    for pool, g in pools.groupby("pool"):
        fit = g[(g["hour"] >= lo) & (g["hour"] <= hi)]["demand"]
        mean, std = fit.mean(), fit.std()
        stats[pool] = (mean, std)
        scaled[pool] = ((g["demand"] - mean) / std).to_numpy()
    return scaled, stats


def build_samples(scaled, pool_names, lead, window):
    """One sample per (pool, target hour s) with s - lead - (window - 1) >= 0."""
    X, y, keys = [], [], []
    for p_index, pool in enumerate(pool_names):
        z = scaled[pool]
        one_hot = np.eye(len(pool_names))[p_index]
        for s in range(lead + window - 1, len(z)):
            first, last = s - lead - (window - 1), s - lead
            check_lead_time(s, lead, last, "LSTM input")

            hour_of_day = s % 24
            time_features = [np.sin(2 * np.pi * hour_of_day / 24), np.cos(2 * np.pi * hour_of_day / 24)]
            # Every time step carries the demand value plus the same target-hour and pool features
            static = np.concatenate([time_features, one_hot])
            steps = [np.concatenate([[z[k]], static]) for k in range(first, last + 1)]

            X.append(steps)
            y.append(z[s])
            keys.append((pool, s))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), keys


def train_one_lead(X, y, keys, cfg, lead):
    lc = cfg["lstm"]
    hours = np.array([s for _, s in keys])
    train = hours <= cfg["hours"]["lstm_train_last_target"]
    v_lo, v_hi = cfg["hours"]["lstm_validation"]
    val = (hours >= v_lo) & (hours <= v_hi)

    X_train, y_train = torch.tensor(X[train]), torch.tensor(y[train])
    X_val, y_val = torch.tensor(X[val]), torch.tensor(y[val])

    # Same seed for every lead so each model starts from the same place
    torch.manual_seed(cfg["seed"])
    model = LSTMForecaster(X.shape[2], lc["hidden_size"], lc["num_layers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lc["learning_rate"])
    loss_fn = nn.MSELoss()
    shuffler = torch.Generator().manual_seed(cfg["seed"])

    best_loss, best_epoch, best_state, waited = float("inf"), 0, None, 0
    for epoch in range(1, lc["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(X_train), generator=shuffler)
        for start in range(0, len(order), lc["batch_size"]):
            batch = order[start:start + lc["batch_size"]]
            optimizer.zero_grad()
            loss = loss_fn(model(X_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        # Early stopping: keep the weights from the best validation epoch
        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= lc["patience"]:
                break

    model.load_state_dict(best_state)
    print(
        f"lead {lead}: {int(train.sum())} training and {int(val.sum())} validation samples, "
        f"stopped at epoch {epoch}, best epoch {best_epoch}, best val MSE {best_loss:.4f}"
    )
    return model, {"lead": lead, "train_samples": int(train.sum()), "val_samples": int(val.sum()),
                   "epochs_run": epoch, "best_epoch": best_epoch, "best_val_mse": best_loss}


def mae_table(forecasts, naive, cfg):
    periods = {"calibration": cfg["hours"]["calibration"], "test": cfg["hours"]["test"]}
    both = forecasts.merge(naive, on=["pool", "target_hour", "lead"])
    rows = []
    for (lead, period), (lo, hi) in [((l, p), periods[p]) for l in cfg["leads"] for p in periods]:
        part = both[(both["lead"] == lead) & (both["target_hour"] >= lo) & (both["target_hour"] <= hi)]
        for pool, g in list(part.groupby("pool")) + [("all pools", part)]:
            rows.append({
                "lead": lead, "period": period, "pool": pool,
                "lstm_mae": g["abs_error"].mean(), "naive_mae": g["naive_abs_error"].mean(),
            })
    table = pd.DataFrame(rows)
    table["lstm_better"] = table["lstm_mae"] < table["naive_mae"]
    return table


def main():
    started = time.time()
    cfg = load_config()
    set_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # single thread keeps CPU results identical between runs

    pools = load_pools(cfg)
    pool_names = sorted(cfg["pools"])
    scaled, stats = scale_demand(pools, cfg)
    actual = pools.set_index(["pool", "hour"])["demand"]

    first_target = cfg["hours"]["calibration"][0]
    window = cfg["lstm"]["window"]
    period = cfg["lstm"]["seasonal_period"]

    forecast_rows, naive_rows, history = [], [], []
    for lead in cfg["leads"]:
        X, y, keys = build_samples(scaled, pool_names, lead, window)
        model, info = train_one_lead(X, y, keys, cfg, lead)
        history.append(info)

        # Not retrained: later targets just get fed the real past demand up to s - lead
        wanted = np.array([s >= first_target for _, s in keys])
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(X[wanted])).numpy()

        for (pool, s), z_hat in zip([k for k, w in zip(keys, wanted) if w], pred):
            mean, std = stats[pool]
            demand_hat = max(float(z_hat) * std + mean, 0.0)
            truth = actual[(pool, s)]
            forecast_rows.append({
                "pool": pool, "target_hour": s, "lead": lead,
                "forecast_demand": demand_hat, "actual_demand": truth,
                "abs_error": abs(demand_hat - truth),
            })

            # Seasonal naive: same hour yesterday, which is known at s - lead
            check_lead_time(s, lead, s - period, "seasonal naive")
            naive_rows.append({
                "pool": pool, "target_hour": s, "lead": lead,
                "naive_abs_error": abs(actual[(pool, s - period)] - truth),
            })

    forecasts = pd.DataFrame(forecast_rows)
    out = ROOT / "data/processed/forecasts.csv"
    forecasts.to_csv(out, index=False)

    mae = mae_table(forecasts, pd.DataFrame(naive_rows), cfg)
    mae.to_csv(ROOT / "results/forecast_mae.csv", index=False)
    pd.DataFrame(history).to_csv(ROOT / "results/lstm_training.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nMAE in demand units (lower is better)")
    print(mae.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    calib = mae[(mae["period"] == "calibration") & (mae["pool"] != "all pools")]
    for lead, g in calib.groupby("lead"):
        print(f"lead {lead}: LSTM beats seasonal naive on calibration hours in {int(g['lstm_better'].sum())} of {len(g)} pools")

    print(f"\nSaved {out.relative_to(ROOT)} ({len(forecasts)} rows), results/forecast_mae.csv, results/lstm_training.csv")
    print(f"Run time: {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
