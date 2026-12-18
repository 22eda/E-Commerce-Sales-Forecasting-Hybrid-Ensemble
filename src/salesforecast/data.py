"""Raw transactions -> clean daily revenue series.

The steps match the thesis notebook (hibrit_model.ipynb) so the numbers agree:
drop cancellations, rows without a customer ID and non-positive quantities or
prices, cap quantity and price at 3xIQR, then sum revenue per calendar day and
fill days without sales with zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config

RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity",
               "InvoiceDate", "Price", "Customer ID", "Country"]


def winsorize_iqr(series: pd.Series, multiplier: float = 3.0) -> pd.Series:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return series.clip(lower=max(q1 - multiplier * iqr, 0), upper=q3 + multiplier * iqr)


def clean_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    df = raw.copy()
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df = df.dropna(subset=["Customer ID"])
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()

    df["Quantity"] = winsorize_iqr(df["Quantity"])
    df["Price"] = winsorize_iqr(df["Price"])
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def to_daily(clean: pd.DataFrame) -> pd.DataFrame:
    day = clean["InvoiceDate"].dt.normalize()
    daily = (clean.assign(date=day)
                  .groupby("date")
                  .agg(revenue=("Revenue", "sum"),
                       units=("Quantity", "sum"),
                       orders=("Invoice", "nunique")))
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="date")
    return daily.reindex(full_range, fill_value=0).reset_index()


def load_daily(path: Path = config.DAILY_CSV) -> pd.Series:
    """Daily revenue as a Series with a daily DatetimeIndex."""
    df = pd.read_csv(path, parse_dates=["date"])
    series = df.set_index("date")["revenue"].astype(float).asfreq("D")
    if series.isna().any():
        raise ValueError("Daily series has gaps; rebuild it with `python -m salesforecast.data`.")
    return series


def build(raw_csv: Path = config.RAW_CSV, out_csv: Path = config.DAILY_CSV) -> pd.DataFrame:
    raw = pd.read_csv(raw_csv, encoding="ISO-8859-1")
    clean = clean_transactions(raw)
    daily = to_daily(clean)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    daily.round({"revenue": 2, "units": 2}).to_csv(out_csv, index=False)
    print(f"raw rows {len(raw):,} -> clean rows {len(clean):,} -> {len(daily)} days -> {out_csv}")
    return daily


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the daily revenue series from raw transactions.")
    parser.add_argument("--raw", type=Path, default=config.RAW_CSV)
    parser.add_argument("--out", type=Path, default=config.DAILY_CSV)
    args = parser.parse_args()
    build(args.raw, args.out)
