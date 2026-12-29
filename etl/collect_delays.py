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
DEFAULT_CORRIDOR_ROUTES = ["292", "410", "545", "550"]
TFNSW_TRIP_UPDATES_URL = "https://api.transport.nsw.gov.au/v1/gtfs/realtime/buses"


def load_lookup_maps() -> tuple[dict[str, str], dict[str, str]]:
    if CORRIDOR_ROUTES_PATH.exists():
        routes_df = pd.read_csv(CORRIDOR_ROUTES_PATH, dtype=str)
    else:
        CORRIDOR_ROUTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        routes_df = pd.DataFrame({"route_short_name": DEFAULT_CORRIDOR_ROUTES})
        routes_df.to_csv(CORRIDOR_ROUTES_PATH, index=False)

    route_col = (
        "route_short_name"
        if "route_short_name" in routes_df.columns
        else routes_df.columns[0]
    )
    route_names = routes_df[route_col].dropna().astype(str).str.strip().tolist()
    route_name_map = {r: r for r in route_names if r}
    trip_route_map: dict[str, str] = {}
    return route_name_map, trip_route_map


def ensure_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS delay_observations (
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


def poll_once(api_key: str, route_name_map: dict[str, str], trip_route_map: dict[str, str], conn: sqlite3.Connection) -> int:
    headers = {
        "Authorization": f"apikey {api_key}",
        "Accept": "application/x-google-protobuf",
    }
    resp = requests.get(TFNSW_TRIP_UPDATES_URL, headers=headers, timeout=30)
    resp.raise_for_status()

    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(resp.content)

    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    allowed_routes = set(route_name_map.keys())

    for entity in feed.entity:
        if not entity.HasField("trip_update"):
            continue
        tu = entity.trip_update
        trip_id = tu.trip.trip_id or ""
        route_id = tu.trip.route_id or trip_route_map.get(trip_id, "")
        route_short = route_name_map.get(route_id, route_id)
        if allowed_routes and route_short not in allowed_routes:
            continue

        for stu in tu.stop_time_update:
            arr_delay = stu.arrival.delay if stu.HasField("arrival") and stu.arrival.HasField("delay") else None
            dep_delay = stu.departure.delay if stu.HasField("departure") and stu.departure.HasField("delay") else None
            if arr_delay is None and dep_delay is None:
                continue
            rows.append(
                (
                    now_iso,
                    trip_id,
                    route_short,
                    stu.stop_id or "",
                    arr_delay,
                    dep_delay,
                )
            )

    if rows:
        conn.executemany(
            """
            INSERT INTO delay_observations (
                collected_at, trip_id, route_short_name, stop_id, arrival_delay, departure_delay
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def run_collector(interval_seconds: int = 60, max_polls: int = 10) -> None:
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
    parser.add_argument("--once", action="store_true", help="Run a single polling cycle and exit")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between polls")
    parser.add_argument("--max-polls", type=int, default=10, help="Maximum polls per run")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_collector(
        interval_seconds=args.interval,
        max_polls=1 if args.once else args.max_polls,
    )