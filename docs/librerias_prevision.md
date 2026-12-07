# Librerías para el Subsistema de Previsión de Demanda

Este documento recoge las librerías de Python seleccionadas para el desarrollo, evaluación y serialización de los modelos predictivos de demanda eléctrica.

## 1. Manipulación de datos y cálculo numérico
* **pandas (`>=2.0`):** Carga de ficheros CSV, limpieza de datos, gestión de series temporales con índice fecha-hora (`DatetimeIndex`), manejo de valores inexistentes y creación de variables retardadas (*lags*) o ventanas móviles.
* **numpy (`>=1.24`):** Operaciones vectorizadas sobre arrays numéricos y cálculos matemáticos auxiliares para métricas y transformaciones.

## 2. Modelos de Regresión (`#22`)
* **scikit-learn (`>=1.3`):** Librería principal de aprendizaje automático supervisado. Se empleará para:
  * Modelos de regresión (*LinearRegression*, *Ridge*, *RandomForestRegressor* o *GradientBoostingRegressor*) usando variables temporales (hora, día de la semana, mes) y retardos de demanda.
  * División ordenada de conjuntos de entrenamiento y prueba (*train/test split* temporal sin barajado).
  * Cálculo de métricas de evaluación (`mean_absolute_error`, `root_mean_squared_error`, `mean_absolute_percentage_error`).

## 3. Modelos de Series Temporales: Suavizado Exponencial y ARIMA (`#23`)
* **statsmodels (`>=0.14`):** Librería estándar en Python para análisis estadístico y modelado clásico de series temporales univariantes. Proporciona:
  * **Suavizado Exponencial (`ExponentialSmoothing` / Holt-Winters):** Ideal para capturar nivel, tendencia y estacionalidad diaria/semanal de la demanda eléctrica.
  * **ARIMA / SARIMAX (`ARIMA`, `SARIMAX`):** Modelos autorregresivos integrados de media móvil con componente estacional para series de demanda horaria.
* **pmdarima *(opcional)*:** Búsqueda automática de hiperparámetros $(p, d, q)(P, D, Q)_s$ mediante `auto_arima` si se requiere ajuste automatizado.

## 4. Serialización y Persistencia de Modelos
* **joblib (`>=1.3`):** Almacenamiento y carga eficiente en disco (carpeta `models/`) de los modelos entrenados para su reutilización sin necesidad de reentrenar.