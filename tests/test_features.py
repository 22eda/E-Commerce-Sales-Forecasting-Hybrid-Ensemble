import numpy as np
import pandas as pd

from salesforecast.features import FEATURE_NAMES, features_for_next_day, make_features


def sample(n=80):
    return pd.Series(np.random.default_rng(0).uniform(100, 200, n),
                     index=pd.date_range("2011-01-01", periods=n, freq="D"))


def test_feature_count_matches_thesis():
    assert len(FEATURE_NAMES) == 38


def test_no_leakage_from_the_target_day_or_later():
    s = sample()
    changed = s.copy()
    changed.iloc[50:] *= 10
    a, b = make_features(s), make_features(changed)
    pd.testing.assert_frame_equal(a.iloc[:51], b.iloc[:51])


def test_next_day_features_match_full_matrix():
    s = sample()
    row = features_for_next_day(s.iloc[:60])
    expected = make_features(s).iloc[[60]]
    pd.testing.assert_frame_equal(row, expected, check_freq=False)
