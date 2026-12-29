import argparse
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from google.transit import gtfs_realtime_pb2

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "transit_delays.db"
CORRIDOR_ROUTES_PATH = BASE_DIR / "data" / "processed" / "corridor_routes.csv"
CORRIDOR_TRIPS_PATH = BASE_DIR / "data" / "processed" / "corridor_trips.csv"
DEFAULT_CORRIDOR_ROUTES = ["292", "410", "545", "550"]
TFNSW_TRIP_UPDATES_URL = "https://api.transport.nsw.gov.au/v1/gtfs/realtime/buses"


def load_lookup_maps() -> tuple[dict[str, str], dict[str, str]]:
    if not CORRIDOR_ROUTES_PATH.exists():
        CORRIDOR_ROUTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"route_short_name": DEFAULT_CORRIDOR_ROUTES}).to_csv(
            CORRIDOR_ROUTES_PATH, index=False
        )

    routes_df = pd.read_csv(CORRIDOR_ROUTES_PATH, dtype=str)
    route_name_map: dict[str, str] = {}
    if "route_id" in routes_df.columns and "route_short_name" in routes_df.columns:
        route_name_map = {
            str(k).strip(): str(v).strip()
            for k, v in zip(routes_df["route_id"], routes_df["route_short_name"])
            if pd.notna(k) and pd.notna(v) and str(k).strip() and str(v).strip()
        }
    else:
        col = (
            "route_short_name"
            if "route_short_name" in routes_df.columns
            else routes_df.columns[0]
        )
        route_name_map = {
            str(r).strip(): str(r).strip()
            for r in routes_df[col].dropna()
            if str(r).strip()
        }

    trip_route_map: dict[str, str] = {}
    if CORRIDOR_TRIPS_PATH.exists():
        trips_df = pd.read_csv(CORRIDOR_TRIPS_PATH, dtype=str)
        if "trip_id" in trips_df.columns and "route_id" in trips_df.columns:
            trip_route_map = {
                str(t).strip(): str(r).strip()
                for t, r in zip(trips_df["trip_id"], trips_df["route_id"])
                if pd.notna(t) and pd.notna(r) and str(t).strip() and str(r).strip()
            }

    return route_name_map, trip_route_map


def ensure_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bus_delays (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            collected_at TEXT NOT NULL,
            trip_id TEXT,
            route_short_name TEXT,
            stop_id TEXT,
            arrival_delay INTEGER,
            departure_delay INTEGER
        )
        """
    )
    conn.commit()
    return conn


def poll_once(
    api_key: str,
    route_name_map: dict[str, str],
    trip_route_map: dict[str, str],
    conn: sqlite3.Connection,
) -> int:
    headers = {
        "Authorization": f"apikey {api_key}",
        "Accept": "application/x-google-protobuf",
    }
    resp = requests.get(TFNSW_TRIP_UPDATES_URL, headers=headers, timeout=20)
    resp.raise_for_status()

    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(resp.content)

    trip_updates = [e.trip_update for e in feed.entity if e.HasField("trip_update")]
    sample_routes = sorted(
        {(tu.trip.route_id or "").strip() for tu in trip_updates if tu.trip.route_id}
    )[:10]
    sample_trips = [(tu.trip.trip_id or "").strip() for tu in trip_updates[:5]]
    print(
        f"[feed] entities={len(feed.entity)} trip_updates={len(trip_updates)} "
        f"sample_routes={sample_routes} sample_trips={sample_trips}"
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    allowed_routes = set(route_name_map.values()) | set(route_name_map.keys())

    for tu in trip_updates:
        trip_id = (tu.trip.trip_id or "").strip()
        route_id = (tu.trip.route_id or "").strip() or trip_route_map.get(trip_id, "")
        route_short = route_name_map.get(route_id, route_id)
        if (
            allowed_routes
            and route_short not in allowed_routes
            and route_id not in allowed_routes
        ):
            continue

        for stu in tu.stop_time_update:
            arr_delay = (
                stu.arrival.delay
                if stu.HasField("arrival") and stu.arrival.HasField("delay")
                else None
            )
            dep_delay = (
                stu.departure.delay
                if stu.HasField("departure") and stu.departure.HasField("delay")
                else None
            )
            if arr_delay is None and dep_delay is None:
                continue
            rows.append(
                (
                    now_iso,
                    trip_id,
                    route_short,
                    (stu.stop_id or "").strip(),
                    arr_delay,
                    dep_delay,
                )
            )

    if rows:
        conn.executemany(
            """
            INSERT INTO bus_delays (
                collected_at, trip_id, route_short_name, stop_id, arrival_delay, departure_delay
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def run_collector(interval_seconds: int = 900, max_polls: int = 1) -> None:
    api_key = os.getenv("TFNSW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TFNSW_API_KEY environment variable is not set.")

    route_name_map, trip_route_map = load_lookup_maps()
    conn = ensure_db(DB_PATH)
    try:
        polls = 0
        while True:
            inserted = poll_once(api_key, route_name_map, trip_route_map, conn)
            print(f"[poll {polls + 1}] inserted {inserted} stop-time rows")
            polls += 1
            if max_polls and polls >= max_polls:
                break
            time.sleep(interval_seconds)
    finally:
        conn.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect TfNSW GTFS-Realtime bus delays")
    parser.add_argument("--once", action="store_true", help="Run a single poll and exit")
    parser.add_argument("--interval", type=int, default=900, help="Seconds between polls")
    parser.add_argument("--max-polls", type=int, default=1, help="Max polls per run")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_collector(
        interval_seconds=args.interval,
        max_polls=1 if args.once else args.max_polls,
    )