"""REST API for the daily revenue forecaster.

    uvicorn api.main:app --reload
    open http://localhost:8000/docs
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from salesforecast import __version__, config
from salesforecast.data import load_daily
from salesforecast.models import CANDIDATES
from salesforecast.train import load

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["bundle"] = load(config.ARTIFACT_DIR)
    STATE["series"] = load_daily()
    STATE["requests"] = 0
    STATE["latency_ms"] = []
    yield
    STATE.clear()


app = FastAPI(title="Daily Revenue Forecast API", version=__version__, lifespan=lifespan,
              description="One-day and multi-day revenue forecasts for the Online Retail II store. "
                          "The champion model is picked by backtest in the training pipeline.")


@app.middleware("http")
async def track_latency(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    if "requests" in STATE:
        STATE["requests"] += 1
        STATE["latency_ms"] = (STATE["latency_ms"] + [(time.perf_counter() - start) * 1000])[-500:]
    return response


class Point(BaseModel):
    date: date
    revenue: float


class Forecast(BaseModel):
    model: str
    trained_until: date
    horizon: int
    forecast: list[Point]


class HistoryIn(BaseModel):
    """New daily revenue, starting no later than the day after `trained_until`."""
    dates: list[date] = Field(min_length=1)
    revenue: list[float] = Field(min_length=1)


def _points(s: pd.Series) -> list[Point]:
    return [Point(date=d.date(), revenue=round(float(v), 2)) for d, v in s.items()]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "bundle" in STATE}


@app.get("/model")
def model_card() -> dict:
    """Champion, when it was trained and how every candidate scored."""
    return STATE["bundle"].summary()


@app.get("/forecast", response_model=Forecast)
def forecast(horizon: int = Query(7, ge=1, le=28),
             model: str | None = Query(None, description=f"One of {list(CANDIDATES)}; default champion")) -> Forecast:
    bundle = STATE["bundle"]
    name = model or bundle.champion
    if name not in bundle.models:
        raise HTTPException(404, f"Unknown model '{name}'. Choose from {list(bundle.models)}.")
    pred = bundle.models[name].forecast(STATE["series"], horizon)
    return Forecast(model=name, trained_until=bundle.trained_until.date(), horizon=horizon,
                    forecast=_points(pred))


@app.post("/forecast", response_model=Forecast)
def forecast_from_history(body: HistoryIn, horizon: int = Query(7, ge=1, le=28)) -> Forecast:
    """Forecast after a history you send (for example a newer week of sales).

    The champion keeps its trained parameters and conditions on your data.
    """
    if len(body.dates) != len(body.revenue):
        raise HTTPException(422, "dates and revenue must have the same length")
    s = pd.Series(body.revenue, index=pd.to_datetime(body.dates), name="revenue", dtype=float).sort_index()
    if s.index.has_duplicates or len(pd.date_range(s.index[0], s.index[-1])) != len(s):
        raise HTTPException(422, "dates must be consecutive days without gaps or duplicates")
    bundle = STATE["bundle"]
    first_new_day = bundle.trained_until + pd.Timedelta(days=1)
    if s.index[0] > first_new_day:
        raise HTTPException(422, f"history must start on or before {first_new_day.date()} "
                                 "so it connects to the data the model was trained on")
    s = pd.concat([STATE["series"].loc[: s.index[0] - pd.Timedelta(days=1)], s])
    pred = bundle.model.forecast(s.asfreq("D"), horizon)
    return Forecast(model=bundle.champion, trained_until=bundle.trained_until.date(), horizon=horizon,
                    forecast=_points(pred))


@app.get("/history")
def history(days: int = Query(90, ge=7, le=800)) -> list[Point]:
    return _points(STATE["series"].iloc[-days:])


@app.get("/metrics")
def service_metrics() -> dict:
    """Basic service monitoring: request count and latency percentiles."""
    lat = pd.Series(STATE["latency_ms"] or [0.0])
    return {"requests": STATE["requests"],
            "latency_ms_p50": round(float(lat.quantile(0.5)), 2),
            "latency_ms_p95": round(float(lat.quantile(0.95)), 2)}
