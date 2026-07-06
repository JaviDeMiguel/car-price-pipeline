"""Fase 1 (Datos): carga, limpieza básica y definición del preprocesador.

Dataset: UCI Automobile Data Set (imports-85).
Objetivo: predecir el precio de un coche a partir de sus características.
https://archive.ics.uci.edu/ml/datasets/automobile

Diseño anti data-leakage: la imputación de nulos y el escalado dependen de
estadísticas (mediana, min/max) que deben calcularse SOLO con el conjunto de
train. Por eso aquí no se transforman los datos: se construye un
ColumnTransformer que, integrado en el Pipeline de entrenamiento, aprende esas
estadísticas únicamente de train y las aplica después a test o a datos nuevos.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# El fichero original no trae cabecera; estos son los nombres oficiales del dataset.
COLUMN_NAMES = [
    "symboling", "normalized_losses", "make", "fuel_type", "aspiration",
    "num_doors", "body_style", "drive_wheels", "engine_location",
    "wheel_base", "length", "width", "height", "curb_weight",
    "engine_type", "num_cylinders", "engine_size", "fuel_system",
    "bore", "stroke", "compression_ratio", "horsepower", "peak_rpm",
    "city_mpg", "highway_mpg", "price",
]

# Columnas numéricas que usaremos como features del modelo.
NUMERIC_FEATURES = [
    "wheel_base", "length", "width", "height", "curb_weight",
    "engine_size", "bore", "stroke", "compression_ratio",
    "horsepower", "peak_rpm", "city_mpg", "highway_mpg",
]

# Columnas categóricas que se codificarán con one-hot encoding.
CATEGORICAL_FEATURES = ["make", "fuel_type", "body_style", "drive_wheels"]

TARGET = "price"

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "imports-85.data"


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Carga el CSV crudo. Los nulos vienen marcados como '?'."""
    return pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza estructural, sin aprender nada de los datos.

    - Elimina las filas sin precio (no sirven para entrenar).
    - Convierte las columnas numéricas a tipo numérico.

    Los nulos de las features NO se imputan aquí: eso lo hace el
    preprocesador dentro del Pipeline, con estadísticas de train.
    """
    df = df.copy()
    df = df.dropna(subset=[TARGET])
    for col in NUMERIC_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa el DataFrame limpio en features crudas X y target y."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Preprocesador de features para integrar en el Pipeline del modelo.

    - Numéricas: imputación con la mediana + normalización min-max a [0, 1].
    - Categóricas: imputación con la moda + one-hot encoding.

    handle_unknown="ignore" permite predecir coches de marcas/carrocerías
    que no estaban en train sin lanzar un error.
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def prepare_dataset(path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Pipeline de la Fase 1: cargar -> limpiar -> separar X (crudas) e y."""
    df = clean_data(load_data(path))
    return split_features_target(df)


if __name__ == "__main__":
    X, y = prepare_dataset()
    nulls = X.isna().sum().sum()
    print(f"Dataset preparado: {X.shape[0]} filas, {X.shape[1]} features crudas")
    print(f"Nulos pendientes de imputar (los tratará el Pipeline): {nulls}")
    print(f"Precio medio: ${y.mean():,.0f}  (min ${y.min():,.0f} / max ${y.max():,.0f})")
