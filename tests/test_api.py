def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_card(client):
    card = client.get("/model").json()
    assert card["champion"] == "sarimax"
    assert card["trained_until"] == "2011-12-09"


def test_forecast_default_and_other_model(client):
    r = client.get("/forecast", params={"horizon": 5}).json()
    assert r["model"] == "sarimax" and len(r["forecast"]) == 5
    assert r["forecast"][0]["date"] == "2011-12-10"
    r = client.get("/forecast", params={"horizon": 3, "model": "log_xgboost"}).json()
    assert r["model"] == "log_xgboost"


def test_forecast_validation(client):
    assert client.get("/forecast", params={"horizon": 0}).status_code == 422
    assert client.get("/forecast", params={"model": "nope"}).status_code == 404


def test_forecast_from_new_history(client):
    body = {"dates": ["2011-12-10", "2011-12-11", "2011-12-12"], "revenue": [0, 20000, 45000]}
    r = client.post("/forecast", params={"horizon": 2}, json=body)
    assert r.status_code == 200
    assert r.json()["forecast"][0]["date"] == "2011-12-13"


def test_forecast_history_must_connect(client):
    body = {"dates": ["2012-01-10"], "revenue": [100]}
    assert client.post("/forecast", json=body).status_code == 422


def test_metrics(client):
    client.get("/health")
    assert client.get("/metrics").json()["requests"] >= 1
