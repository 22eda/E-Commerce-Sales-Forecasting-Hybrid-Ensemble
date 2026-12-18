import pytest

from salesforecast import config
from salesforecast.data import load_daily
from salesforecast.train import run, save


@pytest.fixture(scope="session")
def series():
    return load_daily()


@pytest.fixture(scope="session")
def bundle(series):
    return run(series)


@pytest.fixture(scope="session")
def artifact_dir(bundle, tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    save(bundle, out)
    return out


@pytest.fixture
def client(artifact_dir, monkeypatch):
    from fastapi.testclient import TestClient

    from api.main import app

    monkeypatch.setattr(config, "ARTIFACT_DIR", artifact_dir)
    with TestClient(app) as c:
        yield c
