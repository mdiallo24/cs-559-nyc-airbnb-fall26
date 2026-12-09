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


from airbnb_ml.config import FEATURE_SETS
from airbnb_ml.features.definitions import get_feature_set
from airbnb_ml.features.geographic import GEO_OUTPUT_COLUMNS, LANDMARKS, GeographicFeatures
from airbnb_ml.preprocessing.pipelines import build_preprocessor, to_dense


def coords(lat, lon):
    return pd.DataFrame({"latitude": np.asarray(lat, float), "longitude": np.asarray(lon, float)})


def column(out, name):
    return out[:, GEO_OUTPUT_COLUMNS.index(name)]


@pytest.fixture
def city():
    rng = np.random.default_rng(0)
    return coords(rng.uniform(40.55, 40.88, 300), rng.uniform(-74.15, -73.75, 300))


def test_output_columns_and_landmark_distances(city):
    out = GeographicFeatures().fit(city).transform(city)
    assert out.shape == (len(city), len(GEO_OUTPUT_COLUMNS)) and np.isfinite(out).all()
    expected = haversine_km(city.latitude, city.longitude, *LANDMARKS["times_square"])
    np.testing.assert_allclose(column(out, "dist_times_square_km"), expected, rtol=1e-12)


def test_station_location_has_zero_distance_and_is_counted():
    s = load_subway_stations().iloc[0]
    here = coords([s.latitude], [s.longitude])
    out = GeographicFeatures().fit(here).transform(here)
    assert column(out, "dist_nearest_subway_km")[0] == pytest.approx(0.0, abs=1e-9)
    assert column(out, "subway_stations_within_500m")[0] >= 1


def test_nearest_subway_matches_brute_force(city):
    stations = load_subway_stations()
    out = GeographicFeatures().fit(city).transform(city)
    brute = haversine_km(city.latitude.to_numpy()[:, None], city.longitude.to_numpy()[:, None],
                         stations.latitude.to_numpy()[None, :], stations.longitude.to_numpy()[None, :])
    np.testing.assert_allclose(column(out, "dist_nearest_subway_km"), brute.min(axis=1), rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(column(out, "subway_stations_within_500m"), (brute <= 0.5).sum(axis=1))


def test_distance_grows_moving_away_from_times_square():
    lat0, lon0 = LANDMARKS["times_square"]
    path = coords(lat0 + np.linspace(0, 0.2, 20), np.full(20, lon0))
    assert np.all(np.diff(column(GeographicFeatures().fit(path).transform(path), "dist_times_square_km")) > 0)


def test_rotated_coordinates_preserve_planar_distance(city):
    out = GeographicFeatures().fit(city).transform(city)
    planar = np.hypot(column(out, "rot45_u_km"), column(out, "rot45_v_km"))
    np.testing.assert_allclose(planar, column(out, "dist_times_square_km"), rtol=5e-3)


def test_nothing_is_learned_from_training_rows(city):
    """Fitting on different rows must not change outputs: the leakage guarantee."""
    a = GeographicFeatures().fit(city.iloc[:50]).transform(city)
    b = GeographicFeatures().fit(city.iloc[200:]).transform(city)
    np.testing.assert_array_equal(a, b)


def test_row_order_invariance_and_input_not_mutated(city):
    before = city.copy(deep=True)
    out = GeographicFeatures().fit(city).transform(city)
    order = np.random.default_rng(1).permutation(len(city))
    np.testing.assert_array_equal(out[order], GeographicFeatures().fit(city).transform(city.iloc[order]))
    pd.testing.assert_frame_equal(city, before)


def test_missing_coordinate_gives_nan_row_only():
    frame = coords([40.75, np.nan, 40.70], [-73.98, -73.95, np.nan])
    out = GeographicFeatures().fit(frame).transform(frame)
    assert np.isfinite(out[0]).all() and np.isnan(out[1]).all() and np.isnan(out[2]).all()


def test_infinite_or_missing_columns_are_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        GeographicFeatures().fit(coords([np.inf], [-73.9]))
    with pytest.raises(ValueError, match="latitude"):
        GeographicFeatures().fit(pd.DataFrame({"longitude": [-73.9]}))


def test_clone_pickle_and_feature_names(city, tmp_path):
    fitted = GeographicFeatures().fit(city)
    joblib.dump(fitted, tmp_path / "g.joblib")
    np.testing.assert_array_equal(joblib.load(tmp_path / "g.joblib").transform(city), fitted.transform(city))
    np.testing.assert_array_equal(clone(fitted).fit(city).transform(city), fitted.transform(city))
    assert list(fitted.get_feature_names_out()) == list(GEO_OUTPUT_COLUMNS)


def test_geo_feature_set_extends_location_only():
    geo, location = get_feature_set("geo"), get_feature_set("location")
    assert "geo" in FEATURE_SETS and geo.columns == location.columns
    assert geo.geographic and not any(get_feature_set(n).geographic for n in FEATURE_SETS - {"geo"})


@pytest.mark.parametrize("scaled", [True, False])
def test_geo_preprocessor_adds_named_finite_columns(raw_frame, scaled):
    raw_frame["latitude"] = np.linspace(40.6, 40.85, len(raw_frame))
    raw_frame["longitude"] = np.linspace(-74.05, -73.8, len(raw_frame))
    raw_frame.loc[3, "latitude"] = np.nan
    location = build_preprocessor("location", scale_numeric=scaled).fit(raw_frame)
    geo = build_preprocessor("geo", scale_numeric=scaled).fit(raw_frame)
    names = list(geo.get_feature_names_out())
    assert all(f"geographic__{c}" in names for c in GEO_OUTPUT_COLUMNS)
    assert any(n.startswith("geographic__missingindicator") for n in names)
    assert set(location.get_feature_names_out()) < set(names)
    assert np.isfinite(to_dense(geo.transform(raw_frame))).all()
