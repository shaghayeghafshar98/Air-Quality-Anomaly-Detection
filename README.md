# Air-Quality-Anomaly-Detection

Streamlit dashboard for anomaly detection on low-cost electrochemical air-quality sensor signals.

## Features
- Load Modena dataset (data/modena_raw_clean.csv) or upload your own CSV
- Choose pollutant (CO/NO/NO2/OX), last N rows, and sensitivity
- Compare 3 detectors: Rolling Z-score, Isolation Forest, and a paper-inspired sliding-window baseline
- Agreement sets: All 3 methods agree / At least 2 agree
- Multi-pollutant report table

## Run
pip install -r requirements.txt
streamlit run src/dashboard/app.py

## Paper baseline attribution
See THIRD_PARTY_NOTICES.md
