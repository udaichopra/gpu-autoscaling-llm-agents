"""
Shared pieces for the demand forecasters: per-pool scaling, the two kinds of
PyTorch model (LSTM and lag model), the input builders for each, and one
training loop with early stopping that every model uses. Sharing the loop
means the models are trained in exactly the same way, so comparing their
validation losses is fair.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.common import check_lead_time


def make_deterministic(seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # single thread keeps CPU results identical between runs


def scale_demand(pools, cfg):
    """Scale each pool's demand with the mean and std of hours 0-71 only."""
    lo, hi = cfg["hours"]["lstm_scaler"]
    stats, scaled = {}, {}
    for pool, g in pools.groupby("pool"):
        fit = g[(g["hour"] >= lo) & (g["hour"] <= hi)]["demand"]
        stats[pool] = (fit.mean(), fit.std())
        scaled[pool] = ((g["demand"] - fit.mean()) / fit.std()).to_numpy()
    return scaled, stats


def hour_features(s):
    hour_of_day = s % 24
    return [np.sin(2 * np.pi * hour_of_day / 24), np.cos(2 * np.pi * hour_of_day / 24)]


class LSTMForecaster(nn.Module):
    """One LSTM layer, then a linear layer on the last hidden state."""

    def __init__(self, n_features, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        steps, _ = self.lstm(x)
        return self.out(steps[:, -1]).squeeze(-1)


def lag_model(n_features, hidden):
    """Linear model if hidden is 0, otherwise an MLP with one hidden layer."""
    if hidden == 0:
        return nn.Sequential(nn.Linear(n_features, 1), nn.Flatten(0))
    return nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Flatten(0))


def lstm_samples(scaled, pool_names, lead, window):
    """24 known demand values (hours s-h-23 to s-h) per target s, each step
    also carrying the target's hour of day and the pool one-hot."""
    X, y, keys = [], [], []
    for p_index, pool in enumerate(pool_names):
        z = scaled[pool]
        one_hot = np.eye(len(pool_names))[p_index]
        for s in range(lead + window - 1, len(z)):
            first, last = s - lead - (window - 1), s - lead
            check_lead_time(s, lead, last, "LSTM input")
            static = np.concatenate([hour_features(s), one_hot])
            X.append([np.concatenate([[z[k]], static]) for k in range(first, last + 1)])
            y.append(z[s])
            keys.append((pool, s))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), keys


def lag_samples(scaled, pool_names, lead, period):
    """Lag features only: demand at s-24, demand at s-h (latest known hour),
    hour of day of s and the pool one-hot."""
    X, y, keys = [], [], []
    for p_index, pool in enumerate(pool_names):
        z = scaled[pool]
        for s in range(period, len(z)):
            check_lead_time(s, lead, max(s - period, s - lead), "lag input")
            X.append(np.concatenate([[z[s - period], z[s - lead]], hour_features(s), np.eye(len(pool_names))[p_index]]))
            y.append(z[s])
            keys.append((pool, s))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), keys


def split_masks(keys, cfg):
    hours = np.array([s for _, s in keys])
    v_lo, v_hi = cfg["hours"]["lstm_validation"]
    train = hours <= cfg["hours"]["lstm_train_last_target"]
    val = (hours >= v_lo) & (hours <= v_hi)
    return train, val


def train_with_early_stopping(build_model, X, y, keys, cfg, learning_rate):
    """Adam + MSE on targets <= 59, early stopping on targets 60-71.
    Returns the model with its best validation weights and a short summary."""
    t = cfg["training"]
    train, val = split_masks(keys, cfg)
    X_train, y_train = torch.tensor(X[train]), torch.tensor(y[train])
    X_val, y_val = torch.tensor(X[val]), torch.tensor(y[val])

    # Same seed before every model so each one starts the same way on every run
    torch.manual_seed(cfg["seed"])
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    shuffler = torch.Generator().manual_seed(cfg["seed"])

    best_loss, best_epoch, best_state, waited = float("inf"), 0, None, 0
    for epoch in range(1, t["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(X_train), generator=shuffler)
        for start in range(0, len(order), t["batch_size"]):
            batch = order[start:start + t["batch_size"]]
            optimizer.zero_grad()
            loss_fn(model(X_train[batch]), y_train[batch]).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= t["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "learning_rate": learning_rate,
        "train_samples": int(train.sum()),
        "val_samples": int(val.sum()),
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "best_val_mse": best_loss,
    }
    return model, info


def forecast_rows(model, X, keys, stats, actual, first_target, lead, name):
    """Predict every target >= first_target, unscale, clip at 0."""
    wanted = np.array([s >= first_target for _, s in keys])
    with torch.no_grad():
        pred = model(torch.tensor(X[wanted])).numpy()

    rows = []
    for (pool, s), z_hat in zip([k for k, w in zip(keys, wanted) if w], pred):
        mean, std = stats[pool]
        demand_hat = max(float(z_hat) * std + mean, 0.0)
        truth = actual[(pool, s)]
        rows.append({
            "model": name, "pool": pool, "target_hour": s, "lead": lead,
            "forecast_demand": demand_hat, "actual_demand": truth, "abs_error": abs(demand_hat - truth),
        })
    return pd.DataFrame(rows)
