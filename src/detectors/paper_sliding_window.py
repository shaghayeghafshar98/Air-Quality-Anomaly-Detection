# src/detectors/paper_sliding_window.py
from __future__ import annotations

import io
import contextlib
import pandas as pd

from third_party.airsense.SlidingWindowAnomalyDetection.ZScoreCombinedFilter import CombinedFilter


def detect_paper_sliding_window(
    df: pd.DataFrame,
    value_col: str = "value",
    time_col: str = "timestamp",
    window: int = 288,
    k: float = 3.0,
    q: float = 2.5,
    set_bound: bool = False,
    differences_upper_bound: float = 0.0,
    silence_prints: bool = True,
) -> pd.DataFrame:
    """
    Paper method: CombinedFilter.check_anomaly_rt(x, x_timestamp)
    - x_timestamp MUST be a datetime-like object (not str), because paper code subtracts timestamps.
    """

    out = df.copy()

    if time_col not in out.columns:
        raise KeyError(f"'{time_col}' column not found in df")
    if value_col not in out.columns:
        raise KeyError(f"'{value_col}' column not found in df")

    # Ensure sorted by time for streaming behavior
    out[time_col] = pd.to_datetime(out[time_col])
    out = out.sort_values(time_col).reset_index(drop=True)

    detector = CombinedFilter(
        dataset=None,
        time_col=time_col,
        column_to_analyze=value_col,
        set_bound=set_bound,
        differences_upper_bound=differences_upper_bound,
        k=k,
        q=q,
        window=window,
    )

    flags = []
    null_sink = io.StringIO()

    for x, ts in zip(out[value_col].tolist(), out[time_col].tolist()):
        x = float(x)
        ts_dt = pd.to_datetime(ts).to_pydatetime()  # key fix: real datetime object

        if silence_prints:
            with contextlib.redirect_stdout(null_sink):
                res = detector.check_anomaly_rt(x, ts_dt)
        else:
            res = detector.check_anomaly_rt(x, ts_dt)

        flags.append(bool(res))

    out["paper_sw_is_anomaly"] = flags
    return out
