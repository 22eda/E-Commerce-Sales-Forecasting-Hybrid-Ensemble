"""Training pipeline: backtest every candidate, pick a champion, refit, save.

1. Selection: fit each model on the data before the last TEST+VAL days and
   predict the VAL window one day ahead. The lowest RMSE becomes champion.
2. Evaluation: refit on everything before the TEST window and report
   one-day-ahead test metrics. These numbers are never used for choosing.
3. Production: refit every model on all data up to `as_of` and save the bundle
   the API and dashboard load.

Each run is logged to MLflow (params, metrics, bundle) when it is installed.

    python -m salesforecast.train                 # use all data
    python -m salesforecast.train --as-of 2011-10-31
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import __version__, config
from .data import load_daily
from .features import MIN_HISTORY
from .models import CANDIDATES, Forecaster, make


def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    return {"mae": float(mean_absolute_error(actual, pred)),
            "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
            "r2": float(r2_score(actual, pred))}


@dataclass
class Bundle:
    champion: str
    models: dict[str, Forecaster]
    trained_until: pd.Timestamp
    selection: dict[str, dict]
    test: dict[str, dict]
    backtest: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def model(self) -> Forecaster:
        return self.models[self.champion]

    def summary(self) -> dict:
        return {"champion": self.champion,
                "trained_until": self.trained_until.date().isoformat(),
                "selection_rmse": {k: round(v["rmse"], 1) for k, v in self.selection.items()},
                "test_metrics": {k: {m: round(x, 4 if m == "r2" else 1) for m, x in v.items()}
                                 for k, v in self.test.items()},
                **self.meta}


def _backtest(series: pd.Series, train_end: int, window: pd.DatetimeIndex) -> tuple[dict, pd.DataFrame]:
    """Fit every candidate on series[:train_end] and predict `window` one step ahead."""
    scores, preds = {}, {"actual": series.reindex(window)}
    for name in CANDIDATES:
        model = make(name).fit(series.iloc[:train_end])
        p = model.one_step(series, window)
        preds[name] = p
        scores[name] = metrics(series.reindex(window), p)
    return scores, pd.DataFrame(preds)


def run(series: pd.Series, as_of: str | None = None, test_days: int = config.TEST_DAYS,
        val_days: int = config.VAL_DAYS) -> Bundle:
    started = time.time()
    if as_of:
        series = series.loc[:as_of]
    n = len(series)
    if n < test_days + val_days + 4 * MIN_HISTORY:
        raise ValueError(f"Need more history: got {n} days.")

    val_window = series.index[n - test_days - val_days: n - test_days]
    test_window = series.index[n - test_days:]

    selection, _ = _backtest(series, n - test_days - val_days, val_window)
    champion = min(selection, key=lambda k: selection[k]["rmse"])
    test, backtest = _backtest(series, n - test_days, test_window)

    models = {name: make(name).fit(series) for name in CANDIDATES}
    return Bundle(champion=champion, models=models, trained_until=series.index[-1],
                  selection=selection, test=test, backtest=backtest,
                  meta={"version": __version__, "train_days": n,
                        "train_seconds": round(time.time() - started, 1)})


def save(bundle: Bundle, out_dir: Path = config.ARTIFACT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "bundle.joblib", compress=3)
    (out_dir / "metadata.json").write_text(json.dumps(bundle.summary(), indent=2))
    bundle.backtest.round(2).to_csv(out_dir / "backtest.csv", index_label="date")
    return out_dir


def load(out_dir: Path = config.ARTIFACT_DIR) -> Bundle:
    return joblib.load(out_dir / "bundle.joblib")


def log_to_mlflow(bundle: Bundle, out_dir: Path) -> str | None:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed, skipping tracking")
        return None
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name=f"train-{bundle.trained_until.date()}") as run:
        mlflow.set_tags({"champion": bundle.champion, "trained_until": str(bundle.trained_until.date())})
        mlflow.log_params({"champion": bundle.champion, "train_days": bundle.meta["train_days"],
                           "test_days": config.TEST_DAYS, "val_days": config.VAL_DAYS})
        for name, m in bundle.models.items():
            mlflow.log_params({f"{name}.{k}": v for k, v in m.params.items()
                               if k not in ("n_jobs", "verbosity")})
        for name in bundle.models:
            for k, v in bundle.selection[name].items():
                mlflow.log_metric(f"val_{name}_{k}", v)
            for k, v in bundle.test[name].items():
                mlflow.log_metric(f"test_{name}_{k}", v)
        for k, v in bundle.test[bundle.champion].items():
            mlflow.log_metric(f"champion_test_{k}", v)
        mlflow.log_artifacts(str(out_dir), artifact_path="bundle")
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", help="Train as if today were this date (YYYY-MM-DD).")
    parser.add_argument("--out", type=Path, default=config.ARTIFACT_DIR)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    bundle = run(load_daily(), as_of=args.as_of)
    out = save(bundle, args.out)
    if not args.no_mlflow:
        run_id = log_to_mlflow(bundle, out)
        if run_id:
            print(f"MLflow run {run_id}")
    print(json.dumps(bundle.summary(), indent=2))


if __name__ == "__main__":
    # Import through the package so the pickled Bundle refers to
    # salesforecast.train.Bundle, not __main__.Bundle.
    from salesforecast.train import main as package_main

    package_main()
