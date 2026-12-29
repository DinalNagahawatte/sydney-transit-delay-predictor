# Sydney Transit Delay Predictor (Macquarie Corridor)

End-to-end data engineering and machine learning pipeline that ingests live Transport for NSW (TfNSW) GTFS-Realtime bus feeds, combines them with static GTFS schedule data in SQLite, engineers stop-level delay features in Parquet, and serves delay predictions through an interactive Streamlit dashboard.

## Corridor Scope
- **Routes:** `292`, `410`, `545`, `550` (Macquarie University / Macquarie Park, Marsfield, Epping, Eastwood, Parramatta, Burwood, Chatswood)
- **Data Sources:** TfNSW Static GTFS (`schedule`) + GTFS-Realtime (`v1/gtfs/realtime/buses`)

## Architecture
- `etl/download_static.py` -> `data/static/`
- `etl/load_static.py` -> `data/transit_delays.db` (SQLite)
- `etl/collect_delays.py` -> `data/transit_delays.db` (live trip updates)
- `etl/build_features.py` -> `data/processed/delay_features.parquet`
- `models/train_baseline.py` -> `models/artifacts/` (Random Forest Regressor & Classifier)
- `app/streamlit_app.py` -> Interactive Delay & Risk Dashboard

## Initial Corridor Insights & Baseline Benchmarks (~4,770 Stop Records)
- **Top Bottleneck Stops (Mean Delay):**
  - Burwood Station, Burwood Rd, Stand F (`374.5s` avg)
  - Route 545 — Yates Ave after King St (`370.6s` avg)
  - Route 410 — Park Rd at Cross St (`365.1s` avg)
- **Random Forest Regressor:** `255.15s` (~4.25 min) MAE across weekday evening peak and late-evening snapshots
- **Random Forest Classifier (`>3 min` delay):** `0.60` weighted F1-score (`0.55` recall on delayed stops)

## Quickstart
1. Clone the repository and activate a Python virtual environment:
   `python -m venv venv && venv\Scripts\activate && pip install -r requirements.txt`
2. Add your Transport for NSW Open Data API key to `.env`:
   `TFNSW_API_KEY=your_api_key_here`
3. Run the pipeline and launch the dashboard:
   `python etl/download_static.py`
   `python etl/load_static.py`
   `python etl/collect_delays.py`
   `python etl/build_features.py`
   `python models/train_baseline.py`
   `streamlit run app/streamlit_app.py`