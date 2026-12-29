import joblib
import pandas as pd
import streamlit as st

DATA_PATH = "data/processed/delay_features.parquet"
REG_PATH = "models/artifacts/delay_regressor.joblib"
CLS_PATH = "models/artifacts/delay_classifier.joblib"

st.set_page_config(page_title="Sydney Transit Delay Predictor", page_icon="🚌", layout="wide")
st.title("Sydney Bus Delay Predictor (Macquarie Corridor)")
st.caption("Real-time GTFS-R delay analytics & ML predictions for Routes 292, 410, 545, and 550")


@st.cache_data
def load_data():
    return pd.read_parquet(DATA_PATH).dropna(subset=["stop_name", "stop_lat", "stop_lon"])


@st.cache_resource
def load_models():
    return joblib.load(REG_PATH), joblib.load(CLS_PATH)


df = load_data()
reg_model, cls_model = load_models()

st.sidebar.header("Trip Parameters")
route = st.sidebar.selectbox("Bus Route", sorted(df["route_short_name"].unique()))
route_df = df[df["route_short_name"] == route]

direction = st.sidebar.selectbox("Direction ID", sorted(route_df["direction_id"].unique()))
dir_df = route_df[route_df["direction_id"] == direction]

stops = (
    dir_df[["stop_name", "stop_sequence", "stop_lat", "stop_lon"]]
    .drop_duplicates(subset=["stop_name"])
    .sort_values("stop_sequence")
)
selected_stop = st.sidebar.selectbox("Stop", stops["stop_name"].tolist())
stop_row = stops[stops["stop_name"] == selected_stop].iloc[0]

day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
day_name = st.sidebar.selectbox("Day of Week", day_names, index=1)
day_of_week = day_names.index(day_name)
hour = st.sidebar.slider("Hour of Day (24h)", 0, 23, 18)

is_weekend = int(day_of_week >= 5)
is_peak = int(hour in [7, 8, 9, 15, 16, 17, 18])

features = pd.DataFrame(
    [
        {
            "route_short_name": route,
            "direction_id": direction,
            "stop_sequence": stop_row["stop_sequence"],
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_peak": is_peak,
            "stop_lat": stop_row["stop_lat"],
            "stop_lon": stop_row["stop_lon"],
        }
    ]
)

pred_seconds = reg_model.predict(features)[0]
prob_delayed = cls_model.predict_proba(features)[0][1]

col1, col2, col3 = st.columns(3)
col1.metric("Predicted Delay", f"{pred_seconds / 60:.1f} min", f"{pred_seconds:.0f} sec")
col2.metric(">3 Min Delay Risk", f"{prob_delayed * 100:.1f}%")
col3.metric("Corridor Records Analyzed", f"{len(df):,}")

st.subheader(f"Observed Average Delay by Hour — Route {route}")
hourly = route_df.groupby("hour")["target_delay"].mean().reset_index()
hourly["avg_delay_min"] = (hourly["target_delay"] / 60).round(2)
st.bar_chart(hourly.set_index("hour")["avg_delay_min"])