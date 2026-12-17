"""
===============================================================================
File:        tests/test_pipeline.py
Project:     Heart Disease Prediction MLOps Pipeline
Name:        Sheetal Prakash Baranwal
Student ID:  2025AA05353
Description: Unit and API integration tests verifying preprocessing imputation/
             encoding, model pipeline inference, payload validation, and API
             health responses.
===============================================================================
"""
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import ALL_FEATURES, build_preprocessor
from src.serve import app, state


def _sample_dataframe() -> pd.DataFrame:
    # Build a deterministic synthetic dataset matching the Heart Disease feature schema
    rng = np.random.default_rng(42)
    n = 40
    return pd.DataFrame({
        "age": rng.integers(35, 75, n),
        "sex": rng.integers(0, 2, n),
        "cp": rng.integers(1, 5, n),
        "trestbps": rng.integers(110, 170, n),
        "chol": rng.integers(180, 320, n),
        "fbs": rng.integers(0, 2, n),
        "restecg": rng.integers(0, 3, n),
        "thalach": rng.integers(100, 190, n),
        "exang": rng.integers(0, 2, n),
        "oldpeak": np.round(rng.uniform(0.0, 4.0, n), 1),
        "slope": rng.integers(1, 4, n),
        "ca": rng.integers(0, 4, n),
        "thal": rng.choice([3, 6, 7], n),
        "target": rng.integers(0, 2, n),
    })


def test_preprocessor_handles_missing_and_encodes():
    # Inject missing values and verify the preprocessor transforms all rows with no NaNs left
    df = _sample_dataframe()
    df.loc[0, "chol"] = np.nan
    df.loc[1, "thal"] = np.nan

    prep = build_preprocessor()
    Xt = prep.fit_transform(df[ALL_FEATURES])
    assert Xt.shape[0] == len(df)
    assert not np.isnan(Xt.toarray() if hasattr(Xt, "toarray") else Xt).any()


def test_api_predict_and_validation(tmp_path):
    # Fit a sample pipeline, load it into API state, and test /health, /predict, and 422 errors
    df = _sample_dataframe()
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", LogisticRegression())])
    pipe.fit(df[ALL_FEATURES], df["target"])

    model_file = tmp_path / "model.joblib"
    joblib.dump(pipe, model_file)
    state["model"] = joblib.load(model_file)

    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True

    # Verify valid patient input returns binary prediction and probability in [0.0, 1.0]
    valid_payload = {
        "age": 58, "sex": 1, "cp": 4, "trestbps": 150, "chol": 270,
        "fbs": 0, "restecg": 2, "thalach": 111, "exang": 1,
        "oldpeak": 0.8, "slope": 1, "ca": 0, "thal": 7,
    }
    pred_resp = client.post("/predict", json=valid_payload)
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["confidence"] <= 1.0

    # Verify out-of-range age triggers a Pydantic/FastAPI 422 validation error
    bad_payload = dict(valid_payload, age=-10)
    bad_resp = client.post("/predict", json=bad_payload)
    assert bad_resp.status_code == 422


def test_health_returns_503_when_model_missing(monkeypatch):
    # Ensure /health returns HTTP 503 when no model artifact is loaded in state
    from fastapi.testclient import TestClient
    from src import serve

    with TestClient(serve.app) as client:
        monkeypatch.setitem(serve.state, "model", None)
        resp = client.get("/health")
    assert resp.status_code == 503
