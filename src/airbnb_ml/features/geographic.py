"""Fixed-reference geographic features derived only from listing coordinates.

Nothing here is learned from listings or prices: landmarks and subway stations
are constants, so outputs are identical whichever rows a fold trains on.
"""

import hashlib
from importlib import resources
import io

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import BallTree
from sklearn.utils.validation import check_is_fitted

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


LANDMARKS = {"times_square": (40.7580, -73.9855), "wall_street": (40.7069, -74.0113)}
SUBWAY_RADIUS_KM = 0.5
KM_PER_DEGREE = np.pi * EARTH_RADIUS_KM / 180
GEO_OUTPUT_COLUMNS = (
    "dist_times_square_km", "dist_wall_street_km", "dist_nearest_subway_km",
    "subway_stations_within_500m", "rot45_u_km", "rot45_v_km",
)


class GeographicFeatures(TransformerMixin, BaseEstimator):
    """Landmark and subway distances plus 45-degree rotated coordinates (km from Times Square)."""

    @staticmethod
    def _coordinates(X) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("GeographicFeatures requires a DataFrame with latitude and longitude")
        missing = {"latitude", "longitude"} - set(X.columns)
        if missing:
            raise ValueError(f"GeographicFeatures needs latitude and longitude; missing {sorted(missing)}")
        values = X[["latitude", "longitude"]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError("Nonfinite coordinate")
        return values

    def fit(self, X, y=None):
        self._coordinates(X)
        stations = load_subway_stations()
        # The tree holds only the fixed station table, never listing rows.
        self.station_tree_ = BallTree(np.radians(stations[["latitude", "longitude"]].to_numpy()), metric="haversine")
        self.n_features_in_ = 2
        self.feature_names_in_ = np.asarray(["latitude", "longitude"], dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "station_tree_")
        values = self._coordinates(X)
        out = np.full((len(values), len(GEO_OUTPUT_COLUMNS)), np.nan)
        valid = np.isfinite(values).all(axis=1)
        if valid.any():
            lat, lon = values[valid, 0], values[valid, 1]
            lat0, lon0 = LANDMARKS["times_square"]
            out[valid, 0] = haversine_km(lat, lon, lat0, lon0)
            out[valid, 1] = haversine_km(lat, lon, *LANDMARKS["wall_street"])
            query = np.radians(values[valid])
            out[valid, 2] = self.station_tree_.query(query, k=1)[0][:, 0] * EARTH_RADIUS_KM
            out[valid, 3] = self.station_tree_.query_radius(query, r=SUBWAY_RADIUS_KM / EARTH_RADIUS_KM, count_only=True)
            east = (lon - lon0) * np.cos(np.radians(lat0)) * KM_PER_DEGREE
            north = (lat - lat0) * KM_PER_DEGREE
            out[valid, 4] = (east + north) / np.sqrt(2)
            out[valid, 5] = (north - east) / np.sqrt(2)
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "station_tree_")
        return np.asarray(GEO_OUTPUT_COLUMNS, dtype=object)
