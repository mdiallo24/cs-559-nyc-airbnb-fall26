"""Explicit structured-feature sets shared by all model families."""

from dataclasses import dataclass


FORBIDDEN_FEATURES = frozenset({"id", "host_id", "name", "host_name", "price", "fold", "last_review", "partition"})
LINEAR_MODELS = frozenset({"ols", "ridge", "lasso", "polynomial_ridge"})


@dataclass(frozen=True)
class FeatureSet:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    geographic: bool = False

    @property
    def columns(self) -> tuple[str, ...]:
        return self.numeric + self.categorical


def get_feature_set(name: str) -> FeatureSet:
    if name not in {"basic", "location", "location_reviews", "location_availability", "full", "geo"}:
        raise ValueError(f"Unknown feature set: {name}")
    numeric = ("minimum_nights", "calculated_host_listings_count")
    categorical = ("neighbourhood_group", "room_type")
    if name != "basic":
        numeric += ("latitude", "longitude")
        categorical += ("neighbourhood",)
    if name in {"location_reviews", "full"}:
        numeric += ("number_of_reviews", "reviews_per_month")
    if name in {"location_availability", "full"}:
        numeric += ("availability_365",)
    return FeatureSet(numeric, categorical, geographic=name == "geo")
