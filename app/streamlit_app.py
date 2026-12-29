from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Page Config & Custom UI/UX Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sydney Transit Delay Predictor",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }
        /* KPI Metric Cards */
        div[data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            color: #8B949E;
            font-weight: 500;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.8rem;
            font-weight: 700;
            color: #F0F6FC;
        }
        /* Color-coded Risk Pills */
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
        hr {
            border-color: #30363D;
            margin: 1.5rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. Paths & Schema
# ---------------------------------------------------------------------------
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


@st.cache_data(ttl=5)
def load_data(mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_PATH)
    df[ROUTE_COL] = df[ROUTE_COL].astype(str)
    return df


@st.cache_resource
def load_models(reg_mtime: float, clf_mtime: float):
    reg = joblib.load(REG_MODEL_PATH) if REG_MODEL_PATH.exists() else None
    clf = joblib.load(CLF_MODEL_PATH) if CLF_MODEL_PATH.exists() else None
    return reg, clf


def compute_prediction(stop_df: pd.DataFrame, hour_df: pd.DataFrame, dow: int, hour: int, reg_model, clf_model):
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
            X_reg = sample_row[list(reg_model.feature_names_in_)]
            pred_delay_sec = float(reg_model.predict(X_reg)[0])
        except Exception:
            pass

    if clf_model is not None and hasattr(clf_model, "feature_names_in_"):
        try:
            X_clf = sample_row[list(clf_model.feature_names_in_)]
            if hasattr(clf_model, "predict_proba"):
                risk_pct = float(clf_model.predict_proba(X_clf)[0][1] * 100)
        except Exception:
            pass

    pred_delay_sec = max(0.0, pred_delay_sec) if not np.isnan(pred_delay_sec) else 0.0
    risk_pct = float(np.clip(risk_pct, 0.0, 100.0)) if not np.isnan(risk_pct) else 0.0
    return pred_delay_sec, risk_pct


# ---------------------------------------------------------------------------
# 3. Header
# ---------------------------------------------------------------------------
st.title("Sydney Transit Delay Predictor")
st.caption(
    "Macquarie Corridor · Routes 292, 410, 545, 550 · Live TfNSW GTFS-Realtime ETL & ML Pipeline"
)

if not FEATURES_PATH.exists():
    st.error(
        f"Feature file not found at `{FEATURES_PATH}`. "
        "Run `python etl/build_features.py` first."
    )
    st.stop()

data_mtime = FEATURES_PATH.stat().st_mtime
reg_mtime = REG_MODEL_PATH.stat().st_mtime if REG_MODEL_PATH.exists() else 0.0
clf_mtime = CLF_MODEL_PATH.stat().st_mtime if CLF_MODEL_PATH.exists() else 0.0

raw_df = load_data(data_mtime)
reg_model, clf_model = load_models(reg_mtime, clf_mtime)

# ---------------------------------------------------------------------------
# 4. Sidebar Controls & Refresh
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Trip Parameters")
    corridor_only = st.toggle(
        "Macquarie Corridor only (292, 410, 545, 550)",
        value=True,
    )
    scoped_df = (
        raw_df[raw_df[ROUTE_COL].isin(CORRIDOR_ROUTES)].copy()
        if corridor_only
        else raw_df.copy()
    )
    if scoped_df.empty:
        scoped_df = raw_df.copy()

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
    st.subheader("Real-Time Sync")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        if st.button("Refresh now", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
    with col_r2:
        auto_refresh = st.toggle("Live tick", value=False)

    refresh_interval = 15
    if auto_refresh:
        refresh_interval = st.selectbox("Interval (s)", [1, 5, 15, 30], index=2)

    st.markdown("---")
    st.caption(f"Loaded **{len(scoped_df):,}** stop-level records from Parquet.")
    if reg_model is None or clf_model is None:
        st.info("Model artifact not found — showing corridor historical averages.")

# ---------------------------------------------------------------------------
# 5. Live Fragment Renderer
# ---------------------------------------------------------------------------
@st.fragment(run_every=refresh_interval if auto_refresh else None)
def render_dashboard():
    latest_mtime = FEATURES_PATH.stat().st_mtime
    df_latest = load_data(latest_mtime)
    scoped = (
        df_latest[df_latest[ROUTE_COL].isin(CORRIDOR_ROUTES)].copy()
        if corridor_only
        else df_latest.copy()
    )
    if scoped.empty:
        scoped = df_latest.copy()

    r_df = scoped[scoped[ROUTE_COL] == selected_route]
    if r_df.empty:
        r_df = scoped
    s_df = r_df[r_df[STOP_COL] == selected_stop]
    if s_df.empty:
        s_df = r_df
    h_df = s_df[s_df[HOUR_COL] == selected_hour] if HOUR_COL in s_df.columns else s_df

    pred_delay_sec, risk_pct = compute_prediction(
        s_df, h_df, selected_dow, selected_hour, reg_model, clf_model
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
                st.markdown(
                    '<span class="risk-badge risk-low">● Low Delay Risk</span>',
                    unsafe_allow_html=True,
                )
            elif risk_pct < 65:
                st.markdown(
                    '<span class="risk-badge risk-med">● Moderate Delay Risk</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="risk-badge risk-high">● High Delay Risk</span>',
                    unsafe_allow_html=True,
                )
        with c3:
            st.metric("Records Analyzed", f"{len(scoped):,}", f"{len(r_df):,} on Route {selected_route}")

        st.markdown("---")
        st.markdown("#### Average Delay by Hour (seconds)")
        if HOUR_COL in r_df.columns and not r_df.empty:
            hourly = (
                r_df.groupby(HOUR_COL)[DELAY_COL]
                .mean()
                .reset_index()
                .rename(columns={HOUR_COL: "Hour", DELAY_COL: "Mean Delay (s)"})
                .set_index("Hour")
            )
            st.bar_chart(hourly, width="stretch")
        else:
            st.info("No hourly data available for this route.")

    with tab2:
        st.subheader("Top 10 Bottleneck Stops (Highest Mean Delay)")
        min_obs = st.slider("Minimum observations per stop", min_value=1, max_value=50, value=10)

        bottlenecks = (
            scoped.groupby([ROUTE_COL, STOP_COL])[DELAY_COL]
            .agg(["count", "mean"])
            .reset_index()
        )
        bottlenecks = bottlenecks[bottlenecks["count"] >= min_obs]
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
        st.subheader("Average Delay by Route (seconds)")
        by_route = (
            scoped.groupby(ROUTE_COL)[DELAY_COL]
            .mean()
            .sort_values(ascending=False)
            .rename("Mean Delay (s)")
        )
        st.bar_chart(by_route, width="stretch")


render_dashboard()

# ---------------------------------------------------------------------------
# 6. Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "© 2026 Dinal Nagahawatte · Transit data sourced from Transport for NSW Open Data."
)