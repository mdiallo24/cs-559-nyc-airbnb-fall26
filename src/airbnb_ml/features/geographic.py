"""Fixed-reference geographic features derived only from listing coordinates.

Nothing here is learned from listings or prices: landmarks and subway stations
are constants, so outputs are identical whichever rows a fold trains on.
"""

import hashlib
from importlib import resources
import io

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088
STATIONS_SHA256 = "44ed2e8abfa0638b194bdceaeb78a56f44b67c555540ab9169e459306d8d4a63"
STATION_COLUMNS = ["gtfs_stop_id", "stop_name", "borough", "latitude", "longitude"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; broadcasts like NumPy."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_subway_stations() -> pd.DataFrame:
    raw = resources.files("airbnb_ml.features").joinpath("resources", "subway_stations.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != STATIONS_SHA256:
        raise ValueError("Subway station reference does not match its pinned SHA-256")
    frame = pd.read_csv(io.BytesIO(raw), dtype={"gtfs_stop_id": str, "stop_name": str, "borough": str})
    if list(frame.columns) != STATION_COLUMNS or frame.isna().any().any():
        raise ValueError("Subway station reference has an unexpected schema or missing values")
    return frame
