"""Fixed data-quality and eligibility rules; no learned preprocessing or EDA."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd


RAW_COLUMNS = (
    "id", "name", "host_id", "host_name", "neighbourhood_group", "neighbourhood",
    "latitude", "longitude", "room_type", "price", "minimum_nights",
    "number_of_reviews", "last_review", "reviews_per_month",
    "calculated_host_listings_count", "availability_365",
)
INTEGER_COLUMNS = (
    "id", "host_id", "minimum_nights", "number_of_reviews",
    "calculated_host_listings_count", "availability_365",
)
NUMERIC_COLUMNS = (*INTEGER_COLUMNS, "latitude", "longitude", "price", "reviews_per_month")
PROPOSAL_COUNTS = {
    "raw_rows": 48895, "raw_columns": 16, "zero_prices": 11,
    "prices_above_1000": 239, "missing_last_review": 10052,
    "missing_reviews_per_month": 10052,
}


class DataValidationError(ValueError):
    """An input violates a declared rule and must not become a frozen snapshot."""


def read_csv(path: Path) -> pd.DataFrame:
    """Catch duplicate headers before pandas can silently rename them."""
    with path.open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)):
        raise DataValidationError(f"Empty or duplicate CSV header: {path.name}")
    return pd.read_csv(path)


def integer_values(series: pd.Series, label: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    valid = (values.notna() & np.isfinite(values) & values.eq(np.floor(values))
             & values.between(0, np.iinfo(np.int64).max))
    if not valid.all():
        raise DataValidationError(f"{label}: invalid/missing/nonnegative-integer values ({int((~valid).sum())})")
    return values.astype("int64")


def audit_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return raw-feature eligible rows, an exclusion log, and aggregate checks.

    Duplicate IDs and invalid predictors fail rather than being silently dropped.
    Only missing, nonnumeric, nonfinite, or nonpositive target prices are excluded.
    Missing predictors remain missing for fold-local preprocessing in Phase 2.
    """
    if set(raw.columns) != set(RAW_COLUMNS) or len(raw.columns) != len(RAW_COLUMNS):
        raise DataValidationError("Raw schema must contain exactly the 16 declared columns")
    if raw.empty:
        raise DataValidationError("Raw dataset is empty")
    frame = raw.loc[:, RAW_COLUMNS].reset_index(drop=True).copy()
    for name in ("id", "host_id"):
        frame[name] = integer_values(frame[name], name)
        if frame[name].eq(0).any():
            raise DataValidationError(f"{name} must be positive")
    if frame.id.duplicated().any():
        raise DataValidationError(f"Duplicate listing IDs: {int(frame.id.duplicated(keep=False).sum())} rows")

    for name in NUMERIC_COLUMNS:
        values = pd.to_numeric(frame[name], errors="coerce")
        if name != "price":
            bad = (frame[name].notna() & values.isna()) | (values.notna() & ~np.isfinite(values))
            if bad.any():
                raise DataValidationError(f"{name}: nonnumeric or nonfinite predictor ({int(bad.sum())})")
            present = values.dropna()
            if name in INTEGER_COLUMNS:
                integer_values(present, name)
            if name in {"minimum_nights", "number_of_reviews", "calculated_host_listings_count",
                        "availability_365", "reviews_per_month"} and present.lt(0).any():
                raise DataValidationError(f"{name}: negative count/activity")
        frame[name] = values

    # Fixed, deliberately broad NYC sanity bounds; not learned from this sample.
    for name, lower, upper in (("latitude", 40.0, 42.0), ("longitude", -75.0, -73.0),
                               ("availability_365", 0, 365)):
        present = frame[name].dropna()
        if not present.between(lower, upper).all():
            raise DataValidationError(f"{name}: value outside fixed bounds [{lower}, {upper}]")
    for name, allowed in (
        ("neighbourhood_group", {"Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"}),
        ("room_type", {"Entire home/apt", "Private room", "Shared room"}),
    ):
        if not frame[name].dropna().isin(allowed).all():
            raise DataValidationError(f"{name}: unknown 2019 category")
    if pd.to_datetime(frame.last_review.dropna(), format="%Y-%m-%d", errors="coerce").isna().any():
        raise DataValidationError("last_review: invalid date; expected YYYY-MM-DD")

    price = frame.price
    eligible_mask = price.notna() & np.isfinite(price) & price.gt(0)
    reason = pd.Series("nonpositive_price", index=frame.index)
    reason.loc[~np.isfinite(price) & price.notna()] = "nonfinite_price"
    reason.loc[price.isna() & raw.price.reset_index(drop=True).notna()] = "nonnumeric_price"
    reason.loc[raw.price.reset_index(drop=True).isna()] = "missing_price"
    excluded = pd.DataFrame({
        "source_record": np.arange(1, len(frame) + 1),
        "id": frame.id,
        "original_price": raw.price.reset_index(drop=True),
        "reason": reason,
    }).loc[~eligible_mask].reset_index(drop=True)
    eligible = frame.loc[eligible_mask].sort_values("id", kind="stable").reset_index(drop=True)
    if len(eligible) < 10:
        raise DataValidationError("Too few eligible rows for a five-fold development split")

    observed = {
        "raw_rows": len(raw), "raw_columns": len(raw.columns),
        "zero_prices": int(price.eq(0).sum()), "prices_above_1000": int(price.gt(1000).sum()),
        "missing_last_review": int(raw.last_review.isna().sum()),
        "missing_reviews_per_month": int(raw.reviews_per_month.isna().sum()),
    }
    checks = {name: {"expected": expected, "observed": observed[name], "matches": observed[name] == expected}
              for name, expected in PROPOSAL_COUNTS.items()}
    audit = {
        "schema_version": 1,
        "policy": {
            "eligible_target": "finite numeric price > 0",
            "duplicate_ids": "fail; do not deduplicate silently",
            "positive_outliers": "retain; no price cap or learned threshold",
            "missing_predictors": "preserve for fold-local Phase 2 preprocessing",
            "row_order": "ascending listing id (stable sort)",
            "coordinate_sanity_bounds": {"latitude": [40, 42], "longitude": [-75, -73]},
        },
        "raw_rows": len(raw), "eligible_rows": len(eligible), "excluded_rows": len(excluded),
        "exclusion_counts": {str(k): int(v) for k, v in excluded.reason.value_counts().items()},
        "duplicate_listing_ids": 0,
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "schema": {name: {"raw_dtype": str(raw[name].dtype), "parsed_dtype": str(frame[name].dtype),
                           "missing": int(raw[name].isna().sum())} for name in RAW_COLUMNS},
        "eligible_missing_values": {name: int(eligible[name].isna().sum()) for name in RAW_COLUMNS},
        "review_missingness": {
            "missing_activity_with_zero_reviews": int((raw.reviews_per_month.isna() & frame.number_of_reviews.eq(0)).sum()),
            "missing_date_with_zero_reviews": int((raw.last_review.isna() & frame.number_of_reviews.eq(0)).sum()),
            "missing_activity_with_recorded_reviews": int((raw.reviews_per_month.isna() & frame.number_of_reviews.gt(0)).sum()),
        },
        "proposal_checks": checks,
        "proposal_discrepancies": [name for name, check in checks.items() if not check["matches"]],
        "test_metrics_read": False,
        "detailed_eda_performed": False,
    }
    return eligible, excluded, audit
