from __future__ import annotations
import numpy as np
import pandas as pd


def simulate_air_quality(
    days: int = 7,
    freq: str = "5min",
    seed: int = 42,
    base: float = 40.0,
    daily_amp: float = 15.0,
    noise_std: float = 3.0,
    anomaly_rate: float = 0.04,
    inject_fixed: bool = True,
    end_time: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Returns DataFrame with:
      - timestamp
      - value
      - true_is_anomaly (bool)
    """
    rng = np.random.default_rng(seed)

    if end_time is None:
        end_time = pd.Timestamp.now().floor("min")

    step = pd.to_timedelta(freq)
    n_points = int(pd.Timedelta(days=days) / step)
    n_points = max(n_points, 50)

    timestamp = pd.date_range(end=end_time.floor(freq), periods=n_points, freq=freq)

    t = np.arange(n_points)
    daily = daily_amp * np.sin(2 * np.pi * t / (pd.Timedelta(hours=24) / step))
    noise = rng.normal(0, noise_std, size=n_points)
    value = base + daily + noise

    # anomalies
    n_anoms = max(1, int(anomaly_rate * n_points))
    if inject_fixed:
        # evenly spaced anomalies (repeatable and easy to demo)
        idx = np.linspace(int(0.15 * n_points), int(0.95 * n_points), n_anoms, dtype=int)
    else:
        idx = rng.choice(n_points, size=n_anoms, replace=False)

    true = np.zeros(n_points, dtype=bool)
    true[idx] = True

    half = n_anoms // 2
    value[idx[:half]] += rng.uniform(20, 40, size=half)                 # spikes
    value[idx[half:]] -= rng.uniform(20, 35, size=n_anoms - half)       # drops

    return pd.DataFrame({"timestamp": timestamp, "value": value, "true_is_anomaly": true})
