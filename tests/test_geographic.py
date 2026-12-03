"""Fixed-reference geographic features: correctness, nothing learned, no leakage."""

import hashlib
from importlib import resources

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from airbnb_ml.features import geographic
from airbnb_ml.features.geographic import EARTH_RADIUS_KM, haversine_km, load_subway_stations

from test_data_preparation import raw_frame  # noqa: F401  (shared fixture)


def test_haversine_known_values_symmetry_and_zero():
    one_degree = 2 * np.pi * EARTH_RADIUS_KM / 360
    assert haversine_km(0.0, 0.0, 0.0, 1.0) == pytest.approx(one_degree, rel=1e-12)
    assert haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(one_degree, rel=1e-12)
    a = haversine_km(40.7580, -73.9855, 40.7069, -74.0113)
    assert a == pytest.approx(haversine_km(40.7069, -74.0113, 40.7580, -73.9855), rel=1e-15)
    assert 5.9 < a < 6.3
    assert haversine_km(40.7, -74.0, 40.7, -74.0) == 0.0


def test_haversine_is_vectorised():
    out = haversine_km(np.array([40.70, 40.75, 40.80]), -73.95, 40.75, -73.95)
    assert out.shape == (3,) and out[1] == 0.0 and out[0] == pytest.approx(out[2], rel=1e-6)


def test_station_resource_is_pinned_complete_and_inside_nyc():
    raw = resources.files("airbnb_ml.features").joinpath("resources", "subway_stations.csv").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == geographic.STATIONS_SHA256
    stations = load_subway_stations()
    assert list(stations.columns) == ["gtfs_stop_id", "stop_name", "borough", "latitude", "longitude"]
    assert len(stations) == 496 and stations.gtfs_stop_id.is_unique
    assert stations.latitude.between(40.49, 40.92).all() and stations.longitude.between(-74.26, -73.70).all()
    assert set(stations.borough) == {"M", "Bk", "Q", "Bx", "SI"}


def test_tampered_station_file_is_rejected(monkeypatch):
    monkeypatch.setattr(geographic, "STATIONS_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="station reference"):
        load_subway_stations()
