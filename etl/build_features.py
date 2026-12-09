import os
import sqlite3
import pandas as pd

DB_PATH = "data/transit_delays.db"
OUTPUT_PATH = "data/processed/delay_features.parquet"


def build_features():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM bus_delays", conn)
    conn.close()

    df["target_delay"] = df["arrival_delay"].fillna(df["departure_delay"])
    df = df.dropna(subset=["target_delay"]).copy()

    df["collected_dt"] = pd.to_datetime(df["collected_at"], utc=True).dt.tz_convert("Australia/Sydney")
    df = df.sort_values("collected_dt")
    df = df.drop_duplicates(subset=["trip_id", "stop_id"], keep="last").copy()

    trips = pd.read_csv("data/processed/corridor_trips.csv", dtype=str)
    stops = pd.read_csv("data/processed/corridor_stops.csv", dtype=str)

    df = df.merge(trips[["trip_id", "direction_id", "trip_headsign"]], on="trip_id", how="left")
    df = df.merge(stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]], on="stop_id", how="left")

    df["hour"] = df["collected_dt"].dt.hour
    df["day_of_week"] = df["collected_dt"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_peak"] = df["hour"].isin([7, 8, 9, 15, 16, 17, 18]).astype(int)
    df["stop_sequence"] = pd.to_numeric(df["stop_sequence"], errors="coerce")
    df["stop_lat"] = pd.to_numeric(df["stop_lat"], errors="coerce")
    df["stop_lon"] = pd.to_numeric(df["stop_lon"], errors="coerce")
    df["is_delayed_3min"] = (df["target_delay"] > 180).astype(int)

    os.makedirs("data/processed", exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"Saved {len(df)} cleaned stop-level records to {OUTPUT_PATH}")
    print(df.groupby("route_short_name")["target_delay"].agg(["count", "mean", "median", "max"]).round(1))


if __name__ == "__main__":
    build_features()