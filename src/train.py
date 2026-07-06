"""Fase 2 (ML Clásico): entrena un Pipeline completo (preprocesado + Random Forest),
guarda el modelo y las métricas.

El Pipeline se ajusta solo con el conjunto de train, de modo que las
estadísticas de imputación y escalado nunca ven el conjunto de test
(sin data leakage). El artefacto guardado incluye el preprocesamiento,
así que puede predecir directamente sobre datos crudos, nulos incluidos.

Uso:
    python -m src.train
"""

import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_prep import build_preprocessor, prepare_dataset

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """Pipeline completo: preprocesador + Random Forest."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)),
    ])


def train_model(X, y) -> tuple[Pipeline, dict]:
    """Entrena el Pipeline y devuelve el modelo y sus métricas de test.

    El split se hace ANTES de ajustar el preprocesador: la mediana de
    imputación y el min/max del escalado se calculan solo con train.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    metrics = {
        "mse": round(mse, 2),
        "rmse": round(mse**0.5, 2),
        "mae": round(mean_absolute_error(y_test, y_pred), 2),
        "r2": round(r2_score(y_test, y_pred), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    return pipeline, metrics


def save_artifacts(pipeline: Pipeline, metrics: dict) -> None:
    """Guarda el Pipeline entrenado (.joblib) y las métricas (.json)."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> dict:
    X, y = prepare_dataset()
    pipeline, metrics = train_model(X, y)
    save_artifacts(pipeline, metrics)

    print(f"Modelo guardado en {MODEL_PATH}")
    print("Métricas de evaluación (conjunto de test):")
    for name, value in metrics.items():
        print(f"  {name}: {value}")

    ejemplo = X.head(1)
    print(f"\nEjemplo — {ejemplo['make'].iloc[0]} {ejemplo['body_style'].iloc[0]}: "
          f"precio predicho ${pipeline.predict(ejemplo)[0]:,.0f} "
          f"(real ${y.iloc[0]:,.0f})")
    return metrics


if __name__ == "__main__":
    main()
