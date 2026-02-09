# src/detectors/isolation_forest.py
from __future__ import annotations
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_isolation_forest(
    df: pd.DataFrame,
    value_col: str = "value",
    time_col: str = "timestamp",
    train_size: int = 288,
    contamination: float = 0.04,
    n_estimators: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Fit on the first train_size points, then predict anomalies for all points.
    """
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col])
    out = out.sort_values(time_col).reset_index(drop=True)

    X = out[[value_col]].astype(float).to_numpy()
    train_size = max(10, min(train_size, len(out)))

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(X[:train_size])

    # score_samples: higher is "more normal". We'll invert so higher = more anomalous
    score = -model.score_samples(X)
    pred = (model.predict(X) == -1)

    out["if_score"] = score
    out["if_is_anomaly"] = pred
    return out
