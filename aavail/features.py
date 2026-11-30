"""Construct direct 30-day targets and features for a forecast issued before its start date."""

import numpy as np
import pandas as pd

HORIZON = 30
LOOKBACKS = (7, 14, 30, 56, 90)
HISTORY_DAYS = max(LOOKBACKS)
FEATURES = tuple(f"past_{days}" for days in LOOKBACKS) + (
    "prior_year", "prior_year_available", "year_sin", "year_cos",
)
NOVELTY_FEATURES = ("past_30", "past_90")


def model_frame(revenue: pd.Series, include_next: bool = False) -> pd.DataFrame:
    """Index by start date d. Features stop at d-1 and the target spans d through d+29."""
    if include_next:
        next_day = revenue.index[-1] + pd.Timedelta(days=1)
        revenue = revenue.reindex(revenue.index.append(pd.DatetimeIndex([next_day])))
    previous = revenue.shift(1)
    frame = pd.DataFrame(index=revenue.index)
    for days in LOOKBACKS:
        frame[f"past_{days}"] = previous.rolling(days).sum()

    forward = revenue.iloc[::-1].rolling(HORIZON).sum().iloc[::-1]
    prior_year = forward.shift(365)
    frame["prior_year"] = prior_year.fillna(frame["past_30"])
    frame["prior_year_available"] = prior_year.notna().astype(float)
    angle = 2 * np.pi * (frame.index.dayofyear - 1) / 365.25
    frame["year_sin"] = np.sin(angle)
    frame["year_cos"] = np.cos(angle)
    frame["actual"] = forward
    return frame.dropna(subset=["past_90"])
