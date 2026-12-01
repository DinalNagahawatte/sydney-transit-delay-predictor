import os
import requests
from dotenv import load_dotenv
from google.transit import gtfs_realtime_pb2

load_dotenv()
API_KEY = os.getenv("TFNSW_API_KEY")

url = "https://api.transport.nsw.gov.au/v1/gtfs/realtime/buses"
headers = {"Authorization": f"apikey {API_KEY}"}

response = requests.get(url, headers=headers)
response.raise_for_status()

feed = gtfs_realtime_pb2.FeedMessage()
feed.ParseFromString(response.content)

print(f"Total active bus entities: {len(feed.entity)}")
for entity in feed.entity[:5]:
    if entity.HasField("trip_update"):
        tu = entity.trip_update
        first_stop = tu.stop_time_update[0] if tu.stop_time_update else None
        delay = first_stop.arrival.delay if (first_stop and first_stop.HasField("arrival")) else "N/A"
        print(f"Trip: {tu.trip.trip_id} | Route: {tu.trip.route_id} | Delay (sec): {delay}")
