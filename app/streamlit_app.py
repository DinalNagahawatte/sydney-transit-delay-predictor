from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sydney Transit Delay Predictor",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px; }
        div[data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 12px;
            padding: 16px 20px;
        }
        .risk-badge {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-top: 6px;
        }
        .risk-low  { background-color: rgba(46, 160, 67, 0.2);  color: #3FB950; border: 1px solid #2EA043; }
        .risk-med  { background-color: rgba(210, 153, 34, 0.2); color: #D29922; border: 1px solid #BB8009; }
        .risk-high { background-color: rgba(248, 81, 73, 0.2);  color: #F85149; border: 1px solid #DA3633; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_PATH = BASE_DIR / "data" / "processed" / "delay_features.parquet"
REG_MODEL_PATH = BASE_DIR / "models" / "artifacts" / "delay_regressor.joblib"
CLF_MODEL_PATH = BASE_DIR / "models" / "artifacts" / "delay_classifier.joblib"

ROUTE_COL = "route_short_name"
STOP_COL = "stop_name"
DELAY_COL = "arrival_delay"
HOUR_COL = "hour"
DOW_COL = "day_of_week"
CORRIDOR_ROUTES = {"292", "410", "545", "550"}
SYDNEY_TZ = ZoneInfo("Australia/Sydney")


@st.cache_data(ttl=900)
def load_data(mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_PATH)
    df[ROUTE_COL] = df[ROUTE_COL].astype(str)
    return df


@st.cache_resource
def load_models(reg_mtime: float, clf_mtime: float):
    reg = joblib.load(REG_MODEL_PATH) if REG_MODEL_PATH.exists() else None
    clf = joblib.load(CLF_MODEL_PATH) if CLF_MODEL_PATH.exists() else None
    return reg, clf


def compute_prediction(stop_df, hour_df, dow, hour, reg_model, clf_model):
    pred_delay_sec = float(
        hour_df[DELAY_COL].mean() if not hour_df.empty else stop_df[DELAY_COL].mean()
    )
    risk_pct = float(
        (
            (hour_df[DELAY_COL] > 180).mean()
            if not hour_df.empty
            else (stop_df[DELAY_COL] > 180).mean()
        )
        * 100
    )

    sample_row = stop_df.iloc[[0]].copy()
    if HOUR_COL in sample_row.columns:
        sample_row[HOUR_COL] = hour
    if DOW_COL in sample_row.columns:
        sample_row[DOW_COL] = dow

    if reg_model is not None and hasattr(reg_model, "feature_names_in_"):
        try:
            pred_delay_sec = float(reg_model.predict(sample_row[list(reg_model.feature_names_in_)])[0])
        except Exception:
            pass

    if clf_model is not None and hasattr(clf_model, "feature_names_in_"):
        try:
            if hasattr(clf_model, "predict_proba"):
                risk_pct = float(
                    clf_model.predict_proba(sample_row[list(clf_model.feature_names_in_)])[0][1] * 100
                )
        except Exception:
            pass

    pred_delay_sec = max(0.0, pred_delay_sec) if not np.isnan(pred_delay_sec) else 0.0
    risk_pct = float(np.clip(risk_pct, 0.0, 100.0)) if not np.isnan(risk_pct) else 0.0
    return pred_delay_sec, risk_pct


st.title("Sydney Transit Delay Predictor")
st.caption("Macquarie Corridor · Routes 292, 410, 545, 550 · Automated 15-min TfNSW ETL & ML Pipeline")

if not FEATURES_PATH.exists():
    st.error(f"Feature file not found at `{FEATURES_PATH}`.")
    st.stop()

data_mtime = FEATURES_PATH.stat().st_mtime
last_updated = datetime.fromtimestamp(data_mtime, tz=SYDNEY_TZ).strftime("%d %b %Y, %I:%M %p %Z")
reg_mtime = REG_MODEL_PATH.stat().st_mtime if REG_MODEL_PATH.exists() else 0.0
clf_mtime = CLF_MODEL_PATH.stat().st_mtime if CLF_MODEL_PATH.exists() else 0.0

raw_df = load_data(data_mtime)
reg_model, clf_model = load_models(reg_mtime, clf_mtime)

with st.sidebar:
    st.header("Trip Parameters")
    corridor_df = raw_df[raw_df[ROUTE_COL].isin(CORRIDOR_ROUTES)].copy()
    scoped_df = corridor_df if not corridor_df.empty else raw_df.copy()

    routes = sorted(scoped_df[ROUTE_COL].dropna().unique().tolist())
    selected_route = st.selectbox("Bus Route", routes)

    route_df = scoped_df[scoped_df[ROUTE_COL] == selected_route]
    stops = sorted(route_df[STOP_COL].dropna().unique().tolist())
    selected_stop = st.selectbox("Stop", stops)

    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    selected_day_name = st.selectbox("Day of Week", day_names, index=1)
    selected_dow = day_names.index(selected_day_name)

    selected_hour = st.slider("Hour of Day (24h)", min_value=0, max_value=23, value=17)

    st.markdown("---")
    st.caption(f"**Data last updated:** {last_updated}")
    st.caption(f"Loaded **{len(scoped_df):,}** records · auto-refreshes every 15 min.")

stop_df = route_df[route_df[STOP_COL] == selected_stop]
if stop_df.empty:
    stop_df = route_df
hour_df = stop_df[stop_df[HOUR_COL] == selected_hour] if HOUR_COL in stop_df.columns else stop_df

pred_delay_sec, risk_pct = compute_prediction(
    stop_df, hour_df, selected_dow, selected_hour, reg_model, clf_model
)

tab1, tab2 = st.tabs(["Live Delay Predictor", "Corridor Insights & Bottlenecks"])

with tab1:
    st.subheader(f"Route {selected_route} — {selected_stop}")
    st.caption(f"{selected_day_name} at {selected_hour:02d}:00")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Predicted Delay", f"{pred_delay_sec / 60:.1f} min", f"{pred_delay_sec:.0f} sec")
    with c2:
        st.metric(">3 Min Delay Risk", f"{risk_pct:.0f}%")
        if risk_pct < 35:
            st.markdown('<span class="risk-badge risk-low">● Low Delay Risk</span>', unsafe_allow_html=True)
        elif risk_pct < 65:
            st.markdown('<span class="risk-badge risk-med">● Moderate Delay Risk</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="risk-badge risk-high">● High Delay Risk</span>', unsafe_allow_html=True)
    with c3:
        st.metric("Records Analyzed", f"{len(scoped_df):,}", f"{len(route_df):,} on Route {selected_route}")

    st.markdown("---")
    st.markdown("#### Average Delay by Hour (seconds)")
    if HOUR_COL in route_df.columns and not route_df.empty:
        hourly = (
            route_df.groupby(HOUR_COL)[DELAY_COL]
            .mean()
            .reset_index()
            .rename(columns={HOUR_COL: "Hour", DELAY_COL: "Mean Delay (s)"})
            .set_index("Hour")
        )
        st.bar_chart(hourly, width="stretch")

with tab2:
    st.subheader("Top 10 Bottleneck Stops (Highest Mean Delay)")
    bottlenecks = (
        scoped_df.groupby([ROUTE_COL, STOP_COL])[DELAY_COL]
        .agg(["count", "mean"])
        .reset_index()
    )
    bottlenecks = bottlenecks[bottlenecks["count"] >= 10]
    bottlenecks = (
        bottlenecks.rename(
            columns={
                ROUTE_COL: "Route",
                STOP_COL: "Stop",
                "count": "Observations",
                "mean": "Mean Delay (s)",
            }
        )
        .sort_values("Mean Delay (s)", ascending=False)
        .head(10)
    )
    bottlenecks["Mean Delay (s)"] = bottlenecks["Mean Delay (s)"].round(1)
    st.dataframe(bottlenecks, width="stretch", hide_index=True)

st.markdown("---")
st.caption("© 2026 Dinal Nagahawatte · Transit data sourced from Transport for NSW Open Data.")