import pytest

from salesforecast.models import CANDIDATES


@pytest.mark.parametrize("name", list(CANDIDATES))
def test_forecast_shape_and_sign(bundle, series, name):
    fc = bundle.models[name].forecast(series, 10)
    assert len(fc) == 10
    assert fc.index[0] == series.index[-1] + __import__("pandas").Timedelta(days=1)
    assert (fc >= 0).all()


def test_naive_repeats_last_week(bundle, series):
    fc = bundle.models["naive_last_week"].forecast(series, 7)
    assert fc.tolist() == series.iloc[-7:].tolist()
