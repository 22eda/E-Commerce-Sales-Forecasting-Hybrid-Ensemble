"""Forecasters with one interface, so the pipeline can compare and swap them.

Every model can:
- `fit(train)`: learn from a daily revenue series,
- `one_step(series, dates)`: predict each date in `dates` knowing the actual
  revenue of every earlier day (the thesis evaluation setup),
- `forecast(history, horizon)`: predict the next `horizon` days after `history`.

The Bi-LSTM and the stacking ensemble from the thesis are not served: they
did not beat SARIMAX, and TensorFlow would make the service image ~10x larger.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from .config import SEED
from .features import MIN_HISTORY, features_for_next_day, make_features


class Forecaster:
    name: str = "base"
    params: dict = {}

    def fit(self, train: pd.Series) -> Forecaster:
        raise NotImplementedError

    def one_step(self, series: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
        raise NotImplementedError

    def forecast(self, history: pd.Series, horizon: int) -> pd.Series:
        raise NotImplementedError


def _future_index(history: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")


class SeasonalNaive(Forecaster):
    """Revenue of the same weekday last week."""

    name = "naive_last_week"
    params = {"season": 7}

    def fit(self, train: pd.Series) -> SeasonalNaive:
        return self

    def one_step(self, series, dates):
        return series.shift(7).reindex(dates).rename(self.name)

    def forecast(self, history, horizon):
        values = list(history.iloc[-7:].to_numpy())
        out = [values[i % 7] for i in range(horizon)]
        return pd.Series(out, index=_future_index(history, horizon), name=self.name)


class Sarimax(Forecaster):
    """SARIMAX(1,1,1)(1,0,1,7), the best model in the thesis."""

    name = "sarimax"
    params = {"order": (1, 1, 1), "seasonal_order": (1, 0, 1, 7)}

    def fit(self, train):
        # Start where the feature-based models start (first 28 days have no
        # complete lags), so all candidates learn from the same days.
        train = train.iloc[MIN_HISTORY:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(train.asfreq("D"), enforce_stationarity=False,
                            enforce_invertibility=False, **self.params)
            self.result_ = model.fit(disp=False)
        self.train_end_ = train.index[-1]
        return self

    def _extend(self, series: pd.Series):
        """Fitted model updated with data after training, parameters unchanged."""
        new = series.loc[series.index > self.train_end_]
        if new.empty:
            return self.result_
        return self.result_.append(new.asfreq("D"), refit=False)

    def one_step(self, series, dates):
        res = self._extend(series.loc[: dates[-1]])
        pred = res.predict(start=dates[0], end=dates[-1])
        return pred.clip(lower=0).rename(self.name)

    def forecast(self, history, horizon):
        res = self._extend(history)
        pred = res.forecast(steps=horizon)
        pred.index = _future_index(history, horizon)
        return pred.clip(lower=0).rename(self.name)


class LogXGBoost(Forecaster):
    """XGBoost on log revenue with the 38 thesis features.

    The number of trees is chosen by early stopping on the last `val_days` of the
    training data it is given, then the model is refitted on all of it, so
    `fit` never looks at data outside `train`.
    """

    name = "log_xgboost"
    params = dict(learning_rate=0.02, max_depth=5, min_child_weight=3, subsample=0.8,
                  colsample_bytree=0.75, colsample_bylevel=0.75, reg_alpha=0.01,
                  reg_lambda=1.5, gamma=0.05, objective="reg:squarederror",
                  random_state=SEED, n_jobs=-1, verbosity=0)

    def __init__(self, val_days: int = 98):
        self.val_days = val_days

    def fit(self, train):
        X = make_features(train).iloc[MIN_HISTORY:]
        y = np.log1p(train.iloc[MIN_HISTORY:])
        n_fit = len(X) - min(self.val_days, len(X) // 5)

        self.scaler_ = StandardScaler().fit(X.iloc[:n_fit])
        Xs = self.scaler_.transform(X)
        probe = XGBRegressor(n_estimators=3000, early_stopping_rounds=100, **self.params)
        probe.fit(Xs[:n_fit], y.iloc[:n_fit], eval_set=[(Xs[n_fit:], y.iloc[n_fit:])], verbose=False)
        self.n_estimators_ = probe.best_iteration + 1

        self.model_ = XGBRegressor(n_estimators=self.n_estimators_, **self.params)
        self.model_.fit(Xs, y, verbose=False)
        return self

    def _predict_rows(self, X: pd.DataFrame) -> np.ndarray:
        return np.maximum(np.expm1(self.model_.predict(self.scaler_.transform(X))), 0)

    def one_step(self, series, dates):
        X = make_features(series.loc[: dates[-1]]).reindex(dates)
        return pd.Series(self._predict_rows(X), index=dates, name=self.name)

    def forecast(self, history, horizon):
        """Recursive: each predicted day becomes history for the next one."""
        h = history.copy()
        for _ in range(horizon):
            X = features_for_next_day(h)
            h.loc[X.index[0]] = self._predict_rows(X)[0]
        return h.iloc[-horizon:].rename(self.name)


CANDIDATES = {cls.name: cls for cls in (SeasonalNaive, Sarimax, LogXGBoost)}


def make(name: str) -> Forecaster:
    return CANDIDATES[name]()
