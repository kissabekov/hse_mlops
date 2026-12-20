import pickle

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app


@pytest.fixture
def api(model, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    with path.open("wb") as f:
        pickle.dump(model, f)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as client:
        yield client


def test_predict(api, model, x):
    row = x.iloc[0].to_dict()
    r = api.post("/predict", json=row)
    expected = round(float(model.predict(pd.DataFrame([row]))[0]), 2)
    assert r.status_code == 200
    assert r.json() == {"price": expected, "currency": "GBP"}


def test_predict_missing(api, x):
    row = x.iloc[0].to_dict()
    row.pop("beds")
    assert api.post("/predict", json=row).status_code == 200


def test_invalid(api, x):
    row = x.iloc[0].to_dict()
    row["accommodates"] = 0
    assert api.post("/predict", json=row).status_code == 422


def test_health(api):
    assert api.get("/health").json() == {"status": "ok"}
