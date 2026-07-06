# Pipeline Automatizado de Predicción de Precios de Coches

![CI](https://github.com/JaviDeMiguel/car-price-pipeline/actions/workflows/ci.yml/badge.svg)

Pipeline de Data/ML con CI/CD que predice el **precio de un coche** a partir de sus
características (potencia, tamaño, marca, tipo de combustible...).

**Dataset:** [UCI Automobile Data Set](https://archive.ics.uci.edu/ml/datasets/automobile)
(205 coches de 1985, incluido en `data/imports-85.data`). Es un dataset público clásico
que trae valores nulos reales (marcados como `?`), perfecto para practicar limpieza de datos.

## Estructura

```
pipeLine/
├── data/imports-85.data      # Dataset crudo (con nulos)
├── src/
│   ├── data_prep.py          # Fase 1: carga, limpieza y normalización
│   └── train.py              # Fase 2: entrenamiento y guardado del modelo
├── tests/
│   ├── test_data_prep.py     # Tests de la limpieza de datos
│   └── test_train.py         # Tests del entrenamiento
├── .github/workflows/ci.yml  # Fase 3: CI con GitHub Actions
└── requirements.txt
```

## Fase 1 — Datos (Pandas + preprocesador sklearn)

`src/data_prep.py`:
1. **Carga** el CSV interpretando los `?` como nulos.
2. **Limpieza estructural**: elimina las filas sin precio y convierte las
   columnas numéricas a tipo numérico.
3. **Define el preprocesador** (`ColumnTransformer`): imputación de nulos
   (mediana / moda), normalización min-max a [0, 1] y one-hot encoding de las
   categóricas (con `handle_unknown="ignore"` para marcas no vistas en train).

```bash
python -m src.data_prep
```

### Diseño anti data-leakage

La imputación y el escalado dependen de estadísticas (mediana, min/max) que
**deben calcularse solo con el conjunto de train**. Si se calcularan sobre todo
el dataset antes del split, información del test se filtraría al entrenamiento
y las métricas serían optimistas. Por eso las transformaciones no se aplican en
la Fase 1: viven dentro del `Pipeline` de sklearn, que las ajusta únicamente
con train (`pipeline.fit(X_train, y_train)`) y las aplica después a test o a
datos nuevos. Un test (`test_preprocessor_does_not_leak_test_statistics`)
verifica este comportamiento.

## Fase 2 — ML Clásico (Scikit-Learn)

`src/train.py` entrena un **Pipeline completo** (preprocesador + Random Forest
Regressor, split 80/20) y lo guarda en `models/model.joblib` con las métricas en
`models/metrics.json`. Como el artefacto incluye el preprocesamiento, puede
predecir directamente sobre datos crudos — nulos y categorías nuevas incluidos:

```python
import joblib
pipeline = joblib.load("models/model.joblib")
pipeline.predict(df_coches_crudos)  # sin preparación previa
```

Métricas calculadas sobre el conjunto de test:

- **MSE / RMSE**: error cuadrático (RMSE en dólares).
- **MAE**: error absoluto medio en dólares.
- **R²**: proporción de la varianza del precio que explica el modelo.

```bash
python -m src.train
```

## Fase 3 — CI/CD (GitHub Actions)

`.github/workflows/ci.yml` se ejecuta en **cada push** y cada pull request:
1. Instala las dependencias.
2. Ejecuta `pytest` → si la limpieza de datos se rompe, el push falla en rojo.
3. Reentrena el modelo como smoke test y lo publica como artefacto del workflow.

## Puesta en marcha local

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pytest -v                     # ejecutar los tests
python -m src.train           # entrenar el modelo
```

## Publicar en GitHub (activa el CI)

```bash
git init
git add .
git commit -m "Pipeline de predicción de precios de coches"
git remote add origin https://github.com/<tu-usuario>/<tu-repo>.git
git push -u origin main
```

> **Nota:** GitHub Actions solo detecta workflows en `.github/workflows/` de la **raíz
> del repositorio**, por lo que esta carpeta `pipeLine/` debe ser su propio repo Git
> (no una subcarpeta de otro repo).
