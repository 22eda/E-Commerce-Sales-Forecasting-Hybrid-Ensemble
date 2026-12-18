"""Monitoring and weekly-retraining replay.

The dataset ends on 2011-12-09, so no new days arrive. To show what the
weekly job does in production, `replay` walks through the last weeks of the
data as if they were happening live:

    for each week:
        1. score the current champion on the days that arrived since it was trained
        2. flag drift if its error is DRIFT_RATIO times worse than at selection
        3. retrain, possibly picking a new champion

    python -m salesforecast.monitor --weeks 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import config
from .data import load_daily
from .train import Bundle, metrics, run


def live_check(bundle: Bundle, series: pd.Series, until: pd.Timestamp) -> dict | None:
    """Score the bundle's champion on days after it was trained, up to `until`."""
    new_days = series.loc[bundle.trained_until + pd.Timedelta(days=1): until].index
    if len(new_days) == 0:
        return None
    pred = bundle.model.one_step(series.loc[:until], new_days)
    live = metrics(series.reindex(new_days), pred)
    reference = bundle.selection[bundle.champion]["mae"]
    ratio = live["mae"] / reference if reference else float("inf")
    return {"days": len(new_days), "live_mae": round(live["mae"], 1),
            "reference_mae": round(reference, 1), "ratio": round(ratio, 2),
            "drift": bool(ratio > config.DRIFT_RATIO)}


def replay(series: pd.Series, weeks: int = 8) -> pd.DataFrame:
    end = series.index[-1]
    cutoffs = [end - pd.Timedelta(weeks=w) for w in range(weeks, -1, -1)]
    rows, previous = [], None
    for cutoff in cutoffs:
        check = live_check(previous, series, cutoff) if previous else None
        bundle = run(series, as_of=str(cutoff.date()))
        rows.append({"week_ending": cutoff.date().isoformat(),
                     "champion_last_week": previous.champion if previous else None,
                     **(check or {}),
                     "new_champion": bundle.champion,
                     "new_champion_test_rmse": round(bundle.test[bundle.champion]["rmse"], 1)})
        print(json.dumps(rows[-1]))
        previous = bundle
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weeks", type=int, default=8)
    parser.add_argument("--out", type=Path, default=config.ARTIFACT_DIR / "replay.csv")
    args = parser.parse_args()
    report = replay(load_daily(), args.weeks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out, index=False)
    print(f"\nreplay report -> {args.out}")
    drifted = report.get("drift", pd.Series(dtype=bool)).fillna(False).astype(bool)
    print(f"weeks with drift: {int(drifted.sum())} of {len(report) - 1}")


if __name__ == "__main__":
    main()
