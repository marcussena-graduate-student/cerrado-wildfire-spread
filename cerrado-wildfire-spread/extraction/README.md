# Dataset Extraction Pipeline

Scripts for constructing the Cerrado wildfire spread dataset from raw
remote-sensing data via Google Earth Engine (GEE).

## Pipeline

1. **`gee_extraction.py`** — Queries VIIRS VNP14A1 active fire detections
   within the Cerrado biome polygon, extracts 64×64 km tiles with 16 input
   channels, and exports as TFRecords/NPZ.

2. **`dbscan_events.py`** — Groups daily fire detections into events via
   DBSCAN (ε=3 km, min. 4 detections, haversine metric).

3. **`propagation_filter.py`** — Filters tiles to retain only those with
   confirmed frontal propagation (fire_novo_adj ≥ 1 within R=3 pixels of
   the previous-day fire front).

## Requirements

- Google Earth Engine account and authentication
- `earthengine-api` Python package

## Note

These scripts are provided for transparency and reproducibility of the
dataset construction. The pre-built dataset is available on Zenodo (see
`data/README.md`).
