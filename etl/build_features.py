import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "transit_delays.db"
TRIPS_PATH = BASE_DIR / "data" / "processed" / "corridor_trips.csv"
STOPS_PATH = BASE_DIR / "data" / "processed" / "corridor_stops.csv"
ROUTES_PATH = BASE_DIR / "data" / "processed" / "corridor_routes.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "delay_features.parquet"

SYDNEY_TZ = "Australia/Sydney"


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def build_features() -> None:
    if not DB_PATH.exists():
        print(f"No DB at {DB_PATH}; keeping existing {OUTPUT_PATH}.")
        return

    conn = sqlite3.connect(DB_PATH)
    try:
        if not _table_exists(conn, "bus_delays"):
            print("Table 'bus_delays' not found; keeping existing delay_features.parquet.")
            return
        df = pd.read_sql_query("SELECT * FROM bus_delays", conn)
    finally:
        conn.close()

    if df.empty:
        print("Table 'bus_delays' has 0 rows; keeping existing delay_features.parquet.")
        return

    arr = pd.to_numeric(df.get("arrival_delay"), errors="coerce")
    dep = pd.to_numeric(df.get("departure_delay"), errors="coerce")
    df["arrival_delay"] = arr
    df["departure_delay"] = dep
    df["target_delay"] = arr.fillna(dep)
    df = df.dropna(subset=["target_delay"]).copy()
    if df.empty:
        print("No non-null delay rows; keeping existing delay_features.parquet.")
        return

    df["collected_dt"] = pd.to_datetime(
        df["collected_at"], utc=True, errors="coerce"
    ).dt.tz_convert(SYDNEY_TZ)
    df = df.sort_values("collected_at")
    df["trip_id"] = df["trip_id"].astype(str).str.strip()
    df["stop_id"] = df["stop_id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["trip_id", "stop_id"], keep="last").copy()

    if "stop_sequence" not in df.columns:
        df["stop_sequence"] = (
            df.groupby("trip_id").cumcount().add(1).astype("int64")
        )
    else:
        df["stop_sequence"] = (
            pd.to_numeric(df["stop_sequence"], errors="coerce")
            .fillna(df.groupby("trip_id").cumcount().add(1))
            .astype("int64")
        )

    if TRIPS_PATH.exists():
        trips = pd.read_csv(TRIPS_PATH, dtype=str)
        trip_cols = [
            c for c in ["trip_id", "route_id", "direction_id", "trip_headsign"]
            if c in trips.columns
        ]
        if "trip_id" in trip_cols:
            trips = trips[trip_cols].drop_duplicates(subset=["trip_id"])
            trips["trip_id"] = trips["trip_id"].astype(str).str.strip()
            df = df.merge(trips, on="trip_id", how="left")

    if STOPS_PATH.exists():
        stops = pd.read_csv(STOPS_PATH, dtype=str)
        stop_cols = [
            c for c in ["stop_id", "stop_name", "stop_lat", "stop_lon"]
            if c in stops.columns
        ]
        if "stop_id" in stop_cols:
            stops = stops[stop_cols].drop_duplicates(subset=["stop_id"])
            stops["stop_id"] = stops["stop_id"].astype(str).str.strip()
            df = df.merge(stops, on="stop_id", how="left")

    if "route_short_name" not in df.columns:
        df["route_short_name"] = df.get("route_id", "")
    df["route_short_name"] = df["route_short_name"].astype(str).str.strip()

    if ROUTES_PATH.exists():
        routes_df = pd.read_csv(ROUTES_PATH, dtype=str)
        if "route_short_name" in routes_df.columns:
            allowed = set(routes_df["route_short_name"].dropna().str.strip())
            if allowed:
                filtered = df[df["route_short_name"].isin(allowed)]
                if not filtered.empty:
                    df = filtered

    if "stop_name" not in df.columns:
        df["stop_name"] = df["stop_id"]
    else:
        df["stop_name"] = df["stop_name"].fillna(df["stop_id"])

    dt_acc = df["collected_dt"].dt
    dow = getattr(dt_acc, "day_of_week", dt_acc.dayofweek)
    df["hour"] = dt_acc.hour.astype("int64")
    df["day_of_week"] = dow.astype("int64")
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype("int64")
    df["is_peak"] = df["hour"].isin([7, 8, 9, 16, 17, 18]).astype("int64")
    df["is_delayed_3m"] = (df["target_delay"] > 180).astype("int64")
    df["rolling_stop_delay_mean"] = (
        df.groupby(["route_short_name", "stop_id"])["target_delay"]
        .transform(lambda s: s.rolling(5, min_periods=1).mean())
        .astype("float64")
    )
    df["log_arrival_delay"] = np.log1p(
        np.clip(df["target_delay"], a_min=0.0, a_max=None)
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df):,} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    build_features()