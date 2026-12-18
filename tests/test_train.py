import pytest


def test_champion_and_thesis_numbers(bundle):
    # SARIMAX wins on validation and reproduces the thesis test result.
    assert bundle.champion == "sarimax"
    assert bundle.test["sarimax"]["rmse"] == pytest.approx(7939.7, abs=1)
    assert bundle.test["naive_last_week"]["rmse"] == pytest.approx(9083.8, abs=1)


def test_as_of_cuts_the_data(series):
    from salesforecast.train import run
    b = run(series, as_of="2011-10-31")
    assert str(b.trained_until.date()) == "2011-10-31"


def test_monitor_live_check(series):
    from salesforecast.monitor import live_check
    from salesforecast.train import run
    b = run(series, as_of="2011-11-01")
    check = live_check(b, series, series.index[-1])
    assert check["days"] == 38
    assert check["live_mae"] > 0
