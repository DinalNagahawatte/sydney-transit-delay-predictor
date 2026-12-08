import os
import sqlite3
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import requests
from dotenv import load_dotenv
from google.transit import gtfs_realtime_pb2

load_dotenv()

API_KEY = os.getenv("TFNSW_API_KEY")
TRIP_UPDATES_URL = "https://api.transport.nsw.gov.au/v1/gtfs/realtime/buses"
DB_PATH = "data/transit_delays.db"
SYDNEY_TZ = ZoneInfo("Australia/Sydney")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bus_delays (
            collected_at TEXT,
            trip_id TEXT,
            route_id TEXT,
            route_short_name TEXT,
            stop_id TEXT,
            stop_sequence INTEGER,
            arrival_delay INTEGER,
            departure_delay INTEGER
        )
        """
    )
    conn.commit()
    return conn


def load_lookup_maps():
    routes_df = pd.read_csv("data/processed/corridor_routes.csv", dtype=str)
    trips_df = pd.read_csv("data/processed/corridor_trips.csv", dtype=str)
    route_name_map = dict(zip(routes_df["route_id"], routes_df["route_short_name"]))
    trip_route_map = dict(zip(trips_df["trip_id"], trips_df["route_id"]))
    return route_name_map, trip_route_map


def poll_once(conn, route_name_map, trip_route_map):
    headers = {"Authorization": f"apikey {API_KEY}"}
    response = requests.get(TRIP_UPDATES_URL, headers=headers, timeout=20)
    response.raise_for_status()

    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(response.content)

    now_sydney = datetime.now(SYDNEY_TZ).isoformat()
    rows = []

    for entity in feed.entity:
        if not entity.HasField("trip_update"):
            continue

        tu = entity.trip_update
        trip_id = tu.trip.trip_id
        route_id = tu.trip.route_id or trip_route_map.get(trip_id, "")

        if route_id not in route_name_map:
            continue

        route_short = route_name_map[route_id]

        for stu in tu.stop_time_update:
            arr_delay = stu.arrival.delay if stu.HasField("arrival") else None
            dep_delay = stu.departure.delay if stu.HasField("departure") else None
            rows.append(
                (
                    now_sydney,
                    trip_id,
                    route_id,
                    route_short,
                    stu.stop_id,
                    stu.stop_sequence,
                    arr_delay,
                    dep_delay,
                )
            )

    if rows:
        conn.executemany(
            """
            INSERT INTO bus_delays (
                collected_at, trip_id, route_id, route_short_name,
                stop_id, stop_sequence, arrival_delay, departure_delay
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    print(f"[{now_sydney}] Logged {len(rows)} stop delay updates.")


def run_collector(interval_seconds=60, max_polls=10):
    conn = init_db()
    route_name_map, trip_route_map = load_lookup_maps()

    for _ in range(max_polls):
        try:
            poll_once(conn, route_name_map, trip_route_map)
        except Exception as exc:
            print(f"Poll error: {exc}")
        time.sleep(interval_seconds)

    conn.close()


if __name__ == "__main__":
    run_collector(interval_seconds=60, max_polls=10)