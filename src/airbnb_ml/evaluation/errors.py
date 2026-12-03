"""Error summaries by borough, room type and fixed price band."""

import numpy as np
import pandas as pd

PRICE_BANDS = [0, 50, 100, 200, 500, np.inf]
BAND_LABELS = ["0-50", "50-100", "100-200", "200-500", "500+"]


def add_price_band(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(price_band=pd.cut(frame.actual, PRICE_BANDS, labels=BAND_LABELS, right=False))


def grouped_errors(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    work = frame.assign(abs_error=(frame.actual - frame.predicted).abs(), residual=frame.actual - frame.predicted)
    return work.groupby(group, observed=True, dropna=False).agg(
        rows=("actual", "size"), mae=("abs_error", "mean"), median_ae=("abs_error", "median"),
        mean_residual=("residual", "mean")).reset_index()
