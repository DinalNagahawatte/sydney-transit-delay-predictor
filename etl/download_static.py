import io
import os
import zipfile
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TFNSW_API_KEY")
BASE_URL = "https://api.transport.nsw.gov.au/v1/gtfs/schedule/buses"

AGENCIES = [
    "GSBC001",
    "GSBC002",
    "GSBC003",
    "GSBC004",
    "GSBC007",
    "GSBC008",
    "GSBC009",
    "GSBC010",
    "GSBC014",
    "SBSC006",
]


def download_bus_schedules():
    headers = {"Authorization": f"apikey {API_KEY}"}

    for agency in AGENCIES:
        url = f"{BASE_URL}/{agency}"
        response = requests.get(url, headers=headers, timeout=30)

        if response.status_code != 200:
            print(f"Skipped {agency}: HTTP {response.status_code}")
            continue

        target_dir = os.path.join("data", "static", agency)
        os.makedirs(target_dir, exist_ok=True)

        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            zf.extractall(target_dir)

        print(f"Downloaded and extracted {agency}")


if __name__ == "__main__":
    download_bus_schedules()