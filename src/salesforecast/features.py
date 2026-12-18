"""The 38 features from the thesis: lags, rolling stats, EMAs, momentum,
calendar and Fourier terms. Every value for day t uses revenue up to t-1 only."""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 3, 7, 14, 21, 28)
WINDOWS = (7, 14, 28)
SPANS = (7, 14, 28)
MIN_HISTORY = max(LAGS)  # rows before this have incomplete features


def make_features(revenue: pd.Series) -> pd.DataFrame:
    """Feature matrix indexed like `revenue`. Rows may hold NaN where history is short."""
    y = revenue.astype(float)
    past = y.shift(1)
    idx = y.index
    f = pd.DataFrame(index=idx)

    for lag in LAGS:
        f[f"lag_{lag}"] = y.shift(lag)
    for w in WINDOWS:
        f[f"rolling_mean_{w}"] = past.rolling(w).mean()
        f[f"rolling_std_{w}"] = past.rolling(w).std()
    for span in SPANS:
        f[f"ema_{span}"] = past.ewm(span=span, adjust=False).mean()

    f["momentum_7"] = f["lag_7"] - f["lag_14"]
    f["momentum_14"] = f["lag_14"] - f["lag_28"]
    f["trend_strength_7"] = f["lag_7"] / (f["rolling_mean_7"] + 1e-9)
    f["trend_strength_14"] = f["lag_14"] / (f["rolling_mean_14"] + 1e-9)

    dow = idx.day_of_week
    doy = idx.day_of_year
    f["day_of_week"] = dow
    f["is_weekend"] = (dow >= 5).astype(int)
    f["month"] = idx.month
    f["quarter"] = idx.quarter
    f["day_of_year"] = doy
    f["week_of_year"] = idx.isocalendar().week.astype(int).to_numpy()
    f["month_end"] = (idx.day >= 25).astype(int)

    for k in (1, 2, 3):
        f[f"sin_week_{k}"] = np.sin(2 * np.pi * k * dow / 7)
        f[f"cos_week_{k}"] = np.cos(2 * np.pi * k * dow / 7)
        f[f"sin_year_{k}"] = np.sin(2 * np.pi * k * doy / 365)
        f[f"cos_year_{k}"] = np.cos(2 * np.pi * k * doy / 365)
    return f


def features_for_next_day(history: pd.Series) -> pd.DataFrame:
    """One-row feature frame for the day after the last day in `history`."""
    next_day = history.index[-1] + pd.Timedelta(days=1)
    extended = pd.concat([history, pd.Series([np.nan], index=[next_day])]).asfreq("D")
    return make_features(extended).iloc[[-1]]


FEATURE_NAMES = list(make_features(pd.Series(
    np.arange(40.0), index=pd.date_range("2020-01-01", periods=40, freq="D"))).columns)
