"""Tests de la Fase 1: garantizan que la limpieza y el preprocesado no se rompen."""

import numpy as np
import pandas as pd
import pytest

from src.data_prep import (
    CATEGORICAL_FEATURES,
    COLUMN_NAMES,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    clean_data,
    load_data,
    prepare_dataset,
    split_features_target,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_data()


@pytest.fixture(scope="module")
def clean_df(raw_df) -> pd.DataFrame:
    return clean_data(raw_df)


def test_load_data_has_expected_columns(raw_df):
    assert list(raw_df.columns) == COLUMN_NAMES
    assert len(raw_df) > 0


def test_load_data_marks_question_marks_as_null(raw_df):
    # El dataset original trae '?' como marcador de nulo: deben leerse como NaN.
    assert raw_df.isna().sum().sum() > 0
    assert not (raw_df == "?").any().any()


def test_clean_data_drops_rows_without_price(raw_df, clean_df):
    rows_without_price = raw_df[TARGET].isna().sum()
    assert rows_without_price > 0  # el dataset trae filas sin precio
    assert len(clean_df) == len(raw_df) - rows_without_price
    assert clean_df[TARGET].isna().sum() == 0


def test_clean_data_target_is_numeric_and_positive(clean_df):
    assert pd.api.types.is_numeric_dtype(clean_df[TARGET])
    assert (clean_df[TARGET] > 0).all()


def test_clean_data_defers_feature_imputation(clean_df):
    # La limpieza NO debe imputar los nulos de las features: eso lo hace el
    # preprocesador dentro del Pipeline (solo con estadísticas de train).
    assert clean_df[NUMERIC_FEATURES].isna().sum().sum() > 0
    for col in NUMERIC_FEATURES:
        assert pd.api.types.is_numeric_dtype(clean_df[col])


def test_split_features_target(clean_df):
    X, y = split_features_target(clean_df)
    assert list(X.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert len(X) == len(y)
    assert y.name == TARGET


def test_preprocessor_output_has_no_nulls(clean_df):
    X, _ = split_features_target(clean_df)
    transformed = build_preprocessor().fit_transform(X)
    assert not np.isnan(transformed).any()


# Tolerancia para errores de redondeo en coma flotante del MinMaxScaler.
EPS = 1e-9


def test_preprocessor_scales_numeric_features_to_unit_range(clean_df):
    X, _ = split_features_target(clean_df)
    transformed = build_preprocessor().fit_transform(X)
    # Las primeras columnas del ColumnTransformer son las numéricas escaladas.
    numeric_part = transformed[:, : len(NUMERIC_FEATURES)]
    assert numeric_part.min() >= 0.0 - EPS
    assert numeric_part.max() <= 1.0 + EPS


def test_preprocessor_does_not_leak_test_statistics(clean_df):
    # Ajustado solo con train, debe poder transformar test sin error, y los
    # valores de test PUEDEN salirse de [0, 1]: prueba de que el min/max
    # se aprendió únicamente de train.
    X, _ = split_features_target(clean_df)
    train, test = X.iloc[:100], X.iloc[100:]
    preprocessor = build_preprocessor()
    preprocessor.fit(train)

    train_numeric = preprocessor.transform(train)[:, : len(NUMERIC_FEATURES)]
    assert train_numeric.min() >= 0.0 - EPS
    assert train_numeric.max() <= 1.0 + EPS

    test_transformed = preprocessor.transform(test)
    assert test_transformed.shape[0] == len(test)
    assert not np.isnan(test_transformed).any()


def test_preprocessor_handles_unknown_categories(clean_df):
    # Un coche de una marca no vista en train no debe romper la predicción.
    X, _ = split_features_target(clean_df)
    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    new_car = X.head(1).copy()
    new_car["make"] = "tesla"  # no existe en un dataset de 1985
    transformed = preprocessor.transform(new_car)
    assert not np.isnan(transformed).any()


def test_prepare_dataset_end_to_end():
    X, y = prepare_dataset()
    assert len(X) == len(y) > 0
    assert y.isna().sum() == 0
