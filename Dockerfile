# One image for the API and the dashboard. The model is trained at build time
# from the small processed series (739 rows), so no binary model is committed.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src:/app SF_ROOT=/app


WORKDIR /app
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
COPY data/processed ./data/processed
COPY start.sh .

RUN python -m salesforecast.train --no-mlflow \
    && python -m salesforecast.monitor --weeks 8 > /dev/null \
    && useradd --create-home app && chown -R app /app
USER app

# APP=api (port 8000) or APP=dashboard (port 8501); PORT overrides the port.
ENV APP=api
EXPOSE 8000 8501
CMD ["./start.sh"]
