import glob
import os
import pandas as pd

TARGET_ROUTES = {"292", "293", "410", "545", "550"}


def load_merged_gtfs(filename):
    paths = glob.glob(f"data/static/**/{filename}", recursive=True)
    if not paths:
        raise FileNotFoundError(f"No {filename} files found inside data/static/")
    frames = [pd.read_csv(p, dtype=str) for p in paths]
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def build_corridor_tables():
    os.makedirs("data/processed", exist_ok=True)

    routes = load_merged_gtfs("routes.txt")
    corridor_routes = routes[routes["route_short_name"].isin(TARGET_ROUTES)].copy()
    corridor_routes = corridor_routes[["route_id", "route_short_name", "route_long_name"]].drop_duplicates()

    trips = load_merged_gtfs("trips.txt")
    corridor_trips = trips[trips["route_id"].isin(corridor_routes["route_id"])].copy()
    corridor_trips = corridor_trips[["trip_id", "route_id", "service_id", "trip_headsign", "direction_id"]].drop_duplicates()

    stop_times = load_merged_gtfs("stop_times.txt")
    corridor_stop_times = stop_times[stop_times["trip_id"].isin(corridor_trips["trip_id"])].copy()

    stops = load_merged_gtfs("stops.txt")
    corridor_stops = stops[stops["stop_id"].isin(corridor_stop_times["stop_id"])].copy()
    corridor_stops = corridor_stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]].drop_duplicates()

    corridor_routes.to_csv("data/processed/corridor_routes.csv", index=False)
    corridor_trips.to_csv("data/processed/corridor_trips.csv", index=False)
    corridor_stops.to_csv("data/processed/corridor_stops.csv", index=False)

    print(f"Saved {len(corridor_routes)} routes, {len(corridor_trips)} trips, {len(corridor_stops)} stops.")


if __name__ == "__main__":
    build_corridor_tables()