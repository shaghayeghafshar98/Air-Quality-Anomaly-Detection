# src/dashboard/app.py
from __future__ import annotations

from pathlib import Path
import sys
from io import BytesIO

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ----------------------------
# Paths so imports work with: streamlit run src/dashboard/app.py
# ----------------------------
ROOT = Path(__file__).resolve().parents[2]  # project root
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from detectors.zscore import detect_zscore
from detectors.isolation_forest import detect_isolation_forest
from detectors.paper_sliding_window import detect_paper_sliding_window


# ----------------------------
# Helpers
# ----------------------------
def infer_time_col(df: pd.DataFrame) -> str:
    for c in ["phenomenon_time", "timestamp", "time", "datetime", "date"]:
        if c in df.columns:
            return c
    return df.columns[0]


@st.cache_data(show_spinner=False)
def load_modena_raw() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "modena_raw_clean.csv")


@st.cache_data(show_spinner=False)
def read_uploaded_csv(csv_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(csv_bytes))


@st.cache_data(show_spinner=False)
def preprocess(df_raw: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df = df_raw.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)
    return df


def available_pollutants_from_columns(df: pd.DataFrame) -> list[str]:
    return sorted({c[:-3] for c in df.columns if c.endswith("_we")})


# ----------------------------
# Sensitivity mapping
# ----------------------------
def map_sensitivity(sens: int) -> dict:
    sens = int(max(1, min(10, sens)))

    # Z threshold: 3.69 -> 2.34 (linear)
    z_thr = 3.69 - (sens - 1) * ((3.69 - 2.34) / 9)

    # IF contamination: 0.02 -> 0.12 (linear)
    if_cont = 0.02 + (sens - 1) * ((0.12 - 0.02) / 9)

    # Paper (k, q)
    paper_k = 3.85 - (sens - 1) * ((3.85 - 2.84) / 9)
    paper_q = 3.17 - (sens - 1) * ((3.17 - 2.54) / 9)

    return {
        "z_threshold": float(round(z_thr, 2)),
        "if_contamination": float(round(if_cont, 3)),
        "paper_k": float(round(paper_k, 2)),
        "paper_q": float(round(paper_q, 2)),
    }


def infer_window_points(df_sorted: pd.DataFrame, time_col: str) -> int:
    t = pd.to_datetime(df_sorted[time_col], errors="coerce").dropna().sort_values()
    dt_med = t.diff().median()
    if pd.isna(dt_med) or dt_med <= pd.Timedelta(0):
        dt_med = pd.Timedelta("5min")
    window = int(pd.Timedelta("1D") / dt_med)
    return max(60, window)


# ----------------------------
# Detectors runner (WE only)
# ----------------------------
@st.cache_data(show_spinner=False)
def run_detectors_on_window(
    df_sorted: pd.DataFrame,
    time_col: str,
    we_col: str,
    window_points: int,
    params: dict,
) -> pd.DataFrame:
    out = df_sorted.copy()

    # Z-score
    z_in = out[[time_col, we_col]].rename(columns={we_col: "value"})
    z_df = detect_zscore(
        z_in,
        value_col="value",
        time_col=time_col,
        window=int(window_points),
        threshold=float(params["z_threshold"]),
    )
    out["z_score"] = z_df["z_score"].values
    out["z_is_anomaly"] = z_df["z_is_anomaly"].astype(bool).values

    # Isolation Forest (your current function API: value_col/time_col/train_size/contamination)
    if_in = out[[time_col, we_col]].rename(columns={we_col: "value"})
    if_df = detect_isolation_forest(
        if_in,
        value_col="value",
        time_col=time_col,
        train_size=int(window_points),
        contamination=float(params["if_contamination"]),
    )
    out["if_score"] = if_df["if_score"].values
    out["if_is_anomaly"] = if_df["if_is_anomaly"].astype(bool).values

    # Paper CombinedFilter (sliding-window)
    paper_in = out[[time_col, we_col]].rename(columns={we_col: "value"})
    paper_df = detect_paper_sliding_window(
        paper_in,
        value_col="value",
        time_col=time_col,
        window=int(window_points),
        k=float(params["paper_k"]),
        q=float(params["paper_q"]),
        silence_prints=True,
    )
    out["paper_is_anomaly"] = paper_df["paper_sw_is_anomaly"].astype(bool).values

    # Agreement
    votes = out[["z_is_anomaly", "if_is_anomaly", "paper_is_anomaly"]].astype(int).sum(axis=1)
    out["agree_all3"] = votes == 3
    out["agree_ge2"] = votes >= 2

    return out


@st.cache_data(show_spinner=False)
def build_pollutant_report(
    df_sorted_all: pd.DataFrame,
    time_col: str,
    use_n: int,
    sens: int,
    window_points: int,
) -> pd.DataFrame:
    params = map_sensitivity(sens)
    rows = []
    for pol in ["co", "no", "no2", "ox"]:
        we = f"{pol}_we"
        if we not in df_sorted_all.columns:
            continue

        df_win = df_sorted_all.tail(use_n).reset_index(drop=True)
        df_pol = run_detectors_on_window(
            df_sorted=df_win,
            time_col=time_col,
            we_col=we,
            window_points=window_points,
            params=params,
        )
        rows.append(
            {
                "Pollutant": pol.upper(),
                "Rows": int(len(df_pol)),
                "Z-score": int(df_pol["z_is_anomaly"].sum()),
                "Isolation Forest": int(df_pol["if_is_anomaly"].sum()),
                "Paper (CombinedFilter)": int(df_pol["paper_is_anomaly"].sum()),
                "All 3": int(df_pol["agree_all3"].sum()),
                "≥2": int(df_pol["agree_ge2"].sum()),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="Air Quality Anomaly Dashboard", layout="wide")
st.title("Air Quality Anomaly Dashboard")

# Session defaults
st.session_state.setdefault("data_ready", False)
st.session_state.setdefault("source", "Paper (Modena)")
st.session_state.setdefault("pollutant", "co")
st.session_state.setdefault("use_n", 5000)
st.session_state.setdefault("sens", 5)
st.session_state.setdefault("uploaded_csv_bytes", None)

# Sidebar (always visible; disabled until data is loaded)
st.sidebar.header("Controls")
if st.sidebar.button("Change data"):
    st.session_state["data_ready"] = False
    st.session_state["uploaded_csv_bytes"] = None
    st.rerun()

disabled_controls = not st.session_state["data_ready"]
st.sidebar.info("Choose the data in the center first." if disabled_controls else "Data loaded. Use controls below.")

st.sidebar.header("Data")
source_sb = st.sidebar.radio(
    "Source",
    ["Paper (Modena)", "Upload CSV"],
    index=0 if st.session_state["source"] == "Paper (Modena)" else 1,
    disabled=disabled_controls,
)
st.session_state["source"] = source_sb

st.sidebar.subheader("Pollutant")
pollutant_sb = st.sidebar.selectbox(
    "Pollutant",
    ["co", "no", "no2", "ox"],
    index=["co", "no", "no2", "ox"].index(st.session_state["pollutant"]) if st.session_state["pollutant"] in ["co", "no", "no2", "ox"] else 0,
    disabled=disabled_controls,
)
st.session_state["pollutant"] = pollutant_sb

st.sidebar.header("Data size (performance)")
use_n_sb = st.sidebar.slider(
    "Use last N rows",
    min_value=500,
    max_value=50000,
    value=int(st.session_state["use_n"]),
    step=500,
    disabled=disabled_controls,
)
st.session_state["use_n"] = use_n_sb

st.sidebar.header("Sensitivity")
sens_sb = st.sidebar.slider(
    "Sensitivity (low → high)",
    1,
    10,
    int(st.session_state["sens"]),
    disabled=disabled_controls,
)
st.session_state["sens"] = sens_sb

# ----------------------------
# Center "first popup" (not a real modal; a centered start screen)
# ----------------------------
if not st.session_state["data_ready"]:
    c1, c2, c3 = st.columns([1, 1.4, 1])
    with c2:
        st.subheader("Choose data")
        st.caption("Select your data source first. After loading, you can control everything from the sidebar.")

        src = st.radio("Data source", ["Paper (Modena)", "Upload CSV"], index=0)
        pol = st.selectbox("Pollutant", ["co", "no", "no2", "ox"], index=0)
        nrows = st.slider("Use last N rows", 500, 50000, 5000, 500)
        sens0 = st.slider("Sensitivity (low → high)", 1, 10, 5)

        uploaded_ok = True
        csv_bytes = None

        if src == "Upload CSV":
            up = st.file_uploader("Upload CSV", type=["csv"])
            uploaded_ok = up is not None
            if up is not None:
                csv_bytes = up.getvalue()
                # quick hint about available pollutants
                try:
                    tmp = read_uploaded_csv(csv_bytes)
                    pfx = available_pollutants_from_columns(tmp)
                    if pfx:
                        st.caption(f"Detected pollutants in CSV: {', '.join(pfx)}")
                    else:
                        st.warning("No '<pollutant>_we' columns found yet (e.g., co_we).")
                except Exception:
                    st.warning("Could not preview the CSV. It will be read after you click Load.")

        colA, colB = st.columns([1, 1])
        with colA:
            load_clicked = st.button("Load data", use_container_width=True, disabled=(src == "Upload CSV" and not uploaded_ok))
        with colB:
            st.button("Cancel", use_container_width=True)

        if load_clicked:
            st.session_state["source"] = src
            st.session_state["pollutant"] = pol
            st.session_state["use_n"] = nrows
            st.session_state["sens"] = sens0
            st.session_state["uploaded_csv_bytes"] = csv_bytes
            st.session_state["data_ready"] = True
            st.rerun()

    st.stop()

# ----------------------------
# Data load (after "Load data")
# ----------------------------
source = st.session_state["source"]
use_n = int(st.session_state["use_n"])
sens = int(st.session_state["sens"])
pollutant = st.session_state["pollutant"]

if source == "Paper (Modena)":
    df_raw = load_modena_raw()
else:
    b = st.session_state.get("uploaded_csv_bytes", None)
    if not b:
        st.error("No CSV bytes found. Click 'Change data' and upload again.")
        st.stop()
    df_raw = read_uploaded_csv(b)

time_col = infer_time_col(df_raw)
df_sorted_all = preprocess(df_raw, time_col=time_col)

# If uploaded CSV, fix pollutant options based on file columns
if source != "Paper (Modena)":
    opts = available_pollutants_from_columns(df_sorted_all)
    if not opts:
        st.error("Uploaded CSV has no '<pollutant>_we' columns (e.g., co_we). Click 'Change data'.")
        st.stop()
    if pollutant not in opts:
        pollutant = opts[0]
        st.session_state["pollutant"] = pollutant

# Safe max N
use_n = int(min(use_n, len(df_sorted_all)))
params = map_sensitivity(sens)
window_points = infer_window_points(df_sorted_all, time_col=time_col)

we_col = f"{pollutant}_we"
if we_col not in df_sorted_all.columns:
    st.error(f"Missing column: {we_col}")
    st.stop()

df_win = df_sorted_all.tail(use_n).reset_index(drop=True)
df = run_detectors_on_window(
    df_sorted=df_win,
    time_col=time_col,
    we_col=we_col,
    window_points=window_points,
    params=params,
)

# ----------------------------
# Main layout: Plot + Counts
# ----------------------------
left, right = st.columns([2.2, 1.0], gap="large")

with left:
    st.subheader("Plot")
    method = st.selectbox(
        "Show anomalies from",
        ["Z-score", "Isolation Forest", "Paper (CombinedFilter)", "None"],
        index=0,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[time_col], y=df[we_col], mode="lines", name="WE"))

    if method == "Z-score":
        a = df[df["z_is_anomaly"]]
        fig.add_trace(go.Scatter(x=a[time_col], y=a[we_col], mode="markers", name="Z-score anomalies"))
    elif method == "Isolation Forest":
        a = df[df["if_is_anomaly"]]
        fig.add_trace(go.Scatter(x=a[time_col], y=a[we_col], mode="markers", name="Isolation Forest anomalies"))
    elif method == "Paper (CombinedFilter)":
        a = df[df["paper_is_anomaly"]]
        fig.add_trace(go.Scatter(x=a[time_col], y=a[we_col], mode="markers", name="Paper anomalies (CombinedFilter)"))

    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Counts")

    rows_n = int(len(df))
    z_n = int(df["z_is_anomaly"].sum())
    if_n = int(df["if_is_anomaly"].sum())
    paper_n = int(df["paper_is_anomaly"].sum())
    all3_n = int(df["agree_all3"].sum())
    ge2_n = int(df["agree_ge2"].sum())

    st.markdown(f"**Rows**  \n# {rows_n:,}")
    st.markdown(f"**Z-score**  \n# {z_n:,}")
    st.markdown(f"**Isolation Forest**  \n# {if_n:,}")
    st.markdown(f"**Paper (CombinedFilter)**  \n# {paper_n:,}")

    st.markdown("---")
    st.markdown("**Agreement (same timestamp):**")
    st.markdown(f"**All 3 methods**  \n# {all3_n:,}")
    st.markdown(f"**At least 2 methods**  \n# {ge2_n:,}")

    st.caption(
        f"window={window_points} | z_th={params['z_threshold']:.2f} | "
        f"IF_contam={params['if_contamination']:.3f} | paper k={params['paper_k']:.2f}, q={params['paper_q']:.2f}"
    )

# ----------------------------
# Results preview (common anomalies only)
# ----------------------------
st.subheader("Results preview (common anomalies: all 3 methods)")

common = df[df["agree_all3"]].copy()
cols_to_show = [time_col, we_col]
for c in ["temperature", "humidity"]:
    if c in df.columns:
        cols_to_show.append(c)
cols_to_show += ["z_is_anomaly", "if_is_anomaly", "paper_is_anomaly"]

st.dataframe(common[cols_to_show].head(2000), use_container_width=True)

st.download_button(
    "Download common anomalies CSV (all 3 methods)",
    data=common[cols_to_show].to_csv(index=False).encode("utf-8"),
    file_name=f"common_all3_{pollutant}.csv",
    mime="text/csv",
)

# ----------------------------
# Reports (all pollutants) — poster-ready
# ----------------------------
st.markdown("---")
st.subheader("Reports")

if source != "Paper (Modena)":
    st.info("For uploaded CSV, this multi-pollutant report may not apply (your file may not contain all CO/NO/NO2/OX).")
else:
    report_df = build_pollutant_report(
        df_sorted_all=df_sorted_all,
        time_col=time_col,
        use_n=use_n,
        sens=sens,
        window_points=window_points,
    )

    st.dataframe(report_df, use_container_width=True)

    st.caption(
        f"Settings: last N={use_n} | sensitivity={sens} | window={window_points} | "
        f"z_th={params['z_threshold']:.2f} | IF_contam={params['if_contamination']:.3f} | "
        f"paper k={params['paper_k']:.2f}, q={params['paper_q']:.2f}"
    )

    st.download_button(
        "Download report CSV (all pollutants)",
        data=report_df.to_csv(index=False).encode("utf-8"),
        file_name="report_all_pollutants.csv",
        mime="text/csv",
    )
