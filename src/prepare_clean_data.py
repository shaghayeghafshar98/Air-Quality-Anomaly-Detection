import os
from pathlib import Path

import pandas as pd


def prepare_clean_data():
    # Project root = one level above this file
    root = Path(__file__).resolve().parents[1]

    raw_path = root / "paper_code" / "df"          # original file from AIrSense repo
    out_path = root / "data" / "modena_raw_clean.csv"

    print(f"Loading raw data from: {raw_path}")

    # Load as CSV (we already tested this)
    df = pd.read_csv(raw_path)

    print("Original shape:", df.shape)

    # Columns we care about for anomaly detection (raw, pre-calibration)
    cols = [
        "phenomenon_time",
        "humidity",
        "temperature",
        "no_we", "no_aux",
        "no2_we", "no2_aux",
        "ox_we", "ox_aux",
        "co_we", "co_aux",
        "status",           # useful later to filter calibration / deployment
    ]

    df = df[cols].copy()

    # Parse time and sort
    df["phenomenon_time"] = pd.to_datetime(df["phenomenon_time"], errors="coerce")
    df = df.dropna(subset=["phenomenon_time"])
    df = df.sort_values("phenomenon_time")

    # Make sure output folder exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_path, index=False)
    print("Cleaned shape:", df.shape)
    print(f"Saved cleaned data to: {out_path}")


if __name__ == "__main__":
    prepare_clean_data()
