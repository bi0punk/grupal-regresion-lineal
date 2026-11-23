# grupal-regresion-lineal

Proyecto académico grupal sobre predicción de temperatura con modelos de regresión para el curso "Fundamentos del Machine Learning" (2025). Implementa y compara múltiples algoritmos de regresión sobre datos climáticos históricos mediante el script `regression_analyzer.py`.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit-learn-F7931E?logo=scikitlearn)](https://scikit-learn.org/)
[![CI](https://github.com/bi0punk/grupal-regresion-lineal/actions/workflows/ci.yml/badge.svg)](https://github.com/bi0punk/grupal-regresion-lineal/actions)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-green)](LICENSE)

## Contenido

- [Características](#características)
- [Arquitectura](#arquitectura)
- [Stack](#stack)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación](#instalación)
- [Uso](#uso)
- [Datos](#datos)
- [Tests / CI](#tests--ci)
- [Limitaciones](#limitaciones)
- [Licencia](#licencia)

## Características

- Pipeline completo de regresión sobre datos climáticos históricos.
- Comparación de múltiples modelos: regresión lineal, Ridge, Lasso, ElasticNet, árbol de decisión.
- Imputación (mediana/moda), tratamiento de outliers, One-Hot Encoding, escalado (StandardScaler) y división train/test.
- Métricas: MAE, R², RMSE.
- Visualización con matplotlib/seaborn (correlaciones, real vs. predicho, residuos).
- Exportación del modelo y del escalador con `joblib`.

## Arquitectura

```mermaid
flowchart TD
  DATA[historia_climatica.csv] --> IMP[Imputación de faltantes: mediana / moda]
  IMP --> OUT[Tratamiento de outliers: clipping IQR]
  OUT --> ENC[One-Hot Encoding de categóricas]
  ENC --> FEAT[Extracción de atributos temporales: año, mes, hora, dia_semana]
  FEAT --> SPLIT[División train/test 80/20]
  SPLIT --> SCALE[StandardScaler]
  SCALE --> MODELS[Modelos: LinearRegression, Ridge, Lasso, ElasticNet, DecisionTree]
  MODELS --> MET[Métricas: MAE, R², RMSE]
  MET --> VIS[Visualizaciones: real vs predicho, residuos, importancia]
  MET --> SAVE[joblib: modelo_temperatura.pkl + scaler_temperatura.pkl]
```

## Stack

- **Lenguaje**: Python 3.12+
- **ML**: scikit-learn (modelos, preprocesamiento, métricas)
- **Datos**: pandas, numpy
- **Visualización**: matplotlib, seaborn
- **Persistencia**: joblib
- **Calidad**: ruff, pytest

## Estructura del repositorio

```
grupal-regresion-lineal/
├── regression_analyzer.py                    # Script principal: análisis y modelos de regresión
├── historia_climatica.csv                    # Dataset (NO versionado, ver Datos)
├── requirements.txt
├── pyproject.toml                            # config pytest + ruff
├── tests/test_smoke.py                       # smoke tests del script
├── .github/workflows/ci.yml
└── README.md
```

Al ejecutar el script se generan en la raíz `modelo_temperatura.pkl` y `scaler_temperatura.pkl` (no versionados).

## Instalación

Requisitos: Python 3.12+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

Coloca el dataset `historia_climatica.csv` en la raíz del repo (ver [Datos](#datos)) y ejecuta:

```bash
python regression_analyzer.py
```

El script imprime el análisis por consola, muestra las gráficas con matplotlib y guarda el modelo y el escalador entrenados. En entornos sin pantalla puedes usar `MPLBACKEND=Agg python regression_analyzer.py` para evitar que las ventanas bloqueen la ejecución.

## Datos

El dataset `historia_climatica.csv` (~13 MB, ~96k filas horarias de clima 2006–) **no se versiona** por tamaño. Se excluye vía `.gitignore`. Para reproducir:

- Consíguelo de la fuente original del curso, o
- Si ya lo tienes localmente, colócalo en la raíz del repo antes de ejecutar el script.

Columnas: `Summary, Precip Type, Temperature (C), Humidity, Wind Speed (km/h), Wind Bearing (degrees), Visibility (km), Loud Cover, Pressure (millibars), Daily Summary, Fecha`.

## Tests / CI

CI: GitHub Actions sobre Python 3.12:

- `ruff check .`
- `pytest -q`

Los smoke tests (`tests/test_smoke.py`) validan que el script exista y sea Python sintácticamente válido, que el dataset no esté versionado y que las dependencias figuren en `requirements.txt`. No ejecutan el análisis (requiere el CSV de ~13 MB y dependencias pesadas).

```bash
pytest -q
```

## Limitaciones

- `regression_analyzer.py` es un script académico monolítico: no hay notebook ni paquete instalable.
- Requiere el dataset externo; sin él el script falla al leer `historia_climatica.csv`.
- La salida es por consola y ventanas de matplotlib; no expone API ni servicio.
- El modelo y el escalador se guardan como artefactos locales, no se publican.

## Licencia

MIT — ver [LICENSE](LICENSE).
