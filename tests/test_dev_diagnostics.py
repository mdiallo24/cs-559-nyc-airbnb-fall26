"""SHAP grouping in the development diagnostics assigns each encoded column to one raw feature."""

import pytest

from airbnb_ml.dev_diagnostics import owning_feature
from airbnb_ml.features.definitions import get_feature_set

COLUMNS = get_feature_set("location").columns


@pytest.mark.parametrize("name, expected", [
    ("numeric__latitude", "latitude"),
    ("numeric__calculated_host_listings_count", "calculated_host_listings_count"),
    ("categorical__room_type_Entire home/apt", "room_type"),
    ("categorical__neighbourhood_Harlem", "neighbourhood"),
    ("categorical__neighbourhood_group_Staten Island", "neighbourhood_group"),
    ("numeric__missingindicator_minimum_nights", "minimum_nights"),
])
def test_encoded_column_belongs_to_one_raw_feature(name, expected):
    assert {"neighbourhood", "neighbourhood_group"} <= set(COLUMNS)
    assert owning_feature(name, COLUMNS) == expected


def test_unknown_encoded_column_is_refused():
    with pytest.raises(ValueError, match="matches no raw feature"):
        owning_feature("numeric__not_a_feature", COLUMNS)
