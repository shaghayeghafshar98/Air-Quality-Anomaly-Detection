# src/detectors/zscore.py
from __future__ import annotations
import pandas as pd


def detect_zscore(
    df: pd.DataFrame,
    value_col: str = "value",
    time_col: str = "timestamp",
    window: int = 288,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Rolling z-score (streaming-friendly):
    - current point is compared against PREVIOUS window (shifted by 1)
    """
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    out = out.sort_values(time_col).reset_index(drop=True)

    s = out[value_col].astype(float)

    mu = s.rolling(window, min_periods=window).mean().shift(1)
    sigma = s.rolling(window, min_periods=window).std(ddof=0).shift(1)

    z = (s - mu) / sigma
    out["z_score"] = z
    out["z_is_anomaly"] = (z.abs() > threshold) & sigma.notna()
    return out
