"""Tests de la Fase 2: el Pipeline entrena, predice sobre datos crudos y se persiste."""

import numpy as np
import joblib
import pytest

from src.data_prep import prepare_dataset
from src.train import build_pipeline, save_artifacts, train_model


@pytest.fixture(scope="module")
def dataset():
    return prepare_dataset()


@pytest.fixture(scope="module")
def trained(dataset):
    X, y = dataset
    return train_model(X, y)


def test_pipeline_has_preprocessor_and_model():
    pipeline = build_pipeline()
    assert list(pipeline.named_steps) == ["preprocessor", "model"]


def test_train_model_returns_metrics(dataset, trained):
    X, _ = dataset
    _, metrics = trained

    for key in ("mse", "rmse", "mae", "r2"):
        assert key in metrics

    assert metrics["mse"] > 0
    assert metrics["n_train"] + metrics["n_test"] == len(X)
    # No pedimos perfección, solo que el modelo aprenda algo mejor que la media.
    assert metrics["r2"] > 0.5


def test_pipeline_predicts_on_raw_data_with_nulls(dataset, trained):
    # El artefacto incluye el preprocesado: debe aceptar datos crudos,
    # incluso con nulos, sin preparación previa.
    X, _ = dataset
    pipeline, _ = trained

    raw = X.head(5).copy()
    raw.loc[raw.index[0], "horsepower"] = np.nan
    raw.loc[raw.index[1], "make"] = None

    predictions = pipeline.predict(raw)
    assert len(predictions) == 5
    assert (predictions > 0).all()


def test_saved_pipeline_roundtrip(dataset, trained, tmp_path, monkeypatch):
    import src.train as train_module

    X, _ = dataset
    pipeline, metrics = trained

    monkeypatch.setattr(train_module, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(train_module, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(train_module, "METRICS_PATH", tmp_path / "metrics.json")

    save_artifacts(pipeline, metrics)

    loaded = joblib.load(tmp_path / "model.joblib")
    original = pipeline.predict(X.head(3))
    restored = loaded.predict(X.head(3))
    np.testing.assert_allclose(original, restored)
