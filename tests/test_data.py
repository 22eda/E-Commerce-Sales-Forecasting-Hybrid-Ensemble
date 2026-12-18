import pandas as pd

from salesforecast.data import clean_transactions, to_daily


def raw(rows):
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    return pd.DataFrame(rows, columns=cols)


def test_cleaning_drops_invalid_rows():
    df = raw([
        ["1", "A", "x", 2, "2011-01-01 10:00", 1.5, 1.0, "UK"],    # kept
        ["C2", "A", "x", 2, "2011-01-01 10:00", 1.5, 1.0, "UK"],   # cancellation
        ["3", "A", "x", 2, "2011-01-01 10:00", 1.5, None, "UK"],   # no customer
        ["4", "A", "x", -1, "2011-01-01 10:00", 1.5, 1.0, "UK"],   # negative quantity
        ["5", "A", "x", 2, "2011-01-01 10:00", 0.0, 1.0, "UK"],    # zero price
    ])
    clean = clean_transactions(df)
    assert clean["Invoice"].tolist() == ["1"]
    assert clean["Revenue"].iloc[0] == 3.0


def test_daily_series_fills_missing_days_with_zero():
    df = raw([
        ["1", "A", "x", 2, "2011-01-01 10:00", 1.0, 1.0, "UK"],
        ["2", "A", "x", 3, "2011-01-03 10:00", 1.0, 1.0, "UK"],
    ])
    daily = to_daily(clean_transactions(df))
    assert daily["revenue"].tolist() == [2.0, 0.0, 3.0]
    assert daily["orders"].tolist() == [1, 0, 1]


def test_processed_series_matches_thesis(series):
    assert len(series) == 739
    assert str(series.index[0].date()) == "2009-12-01"
    assert str(series.index[-1].date()) == "2011-12-09"
