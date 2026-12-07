"""Modelo de regresión para previsión de demanda eléctrica (HU #2 - Tarea #22)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge


def generar_caracteristicas_temporales(df: pd.DataFrame) -> pd.DataFrame:
    """Genera variables de calendario y retardos (lags) a partir del índice temporal.

    Espera un DataFrame con índice DatetimeIndex ('fecha') y columna 'demanda_real'.
    """
    if "demanda_real" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'demanda_real'.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("El índice del DataFrame debe ser de tipo DatetimeIndex.")

    datos = df.copy()
    # Variables de calendario
    datos["hora"] = datos.index.hour
    datos["dia_semana"] = datos.index.day_of_week
    datos["dia_mes"] = datos.index.day
    datos["mes"] = datos.index.month
    datos["es_fin_semana"] = (datos.index.day_of_week >= 5).astype(int)

    # Variables autorregresivas (retardos de demanda)
    datos["lag_1"] = datos["demanda_real"].shift(1)
    datos["lag_24"] = datos["demanda_real"].shift(24)
    datos["media_movil_24"] = datos["demanda_real"].shift(1).rolling(window=24, min_periods=1).mean()

    datos = datos.dropna()
    return datos


def dividir_train_test_temporal(
    datos: pd.DataFrame, proporcion_test: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide la serie temporal en entrenamiento y prueba respetando el orden cronológico."""
    if not 0 < proporcion_test < 1:
        raise ValueError("proporcion_test debe estar entre 0 y 1.")

    corte = int(len(datos) * (1 - proporcion_test))
    train = datos.iloc[:corte]
    test = datos.iloc[corte:]

    X_train = train.drop(columns=["demanda_real"])
    y_train = train["demanda_real"]
    X_test = test.drop(columns=["demanda_real"])
    y_test = test["demanda_real"]

    return X_train, X_test, y_train, y_test


def entrenar_modelo_regresion(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tipo: str = "random_forest",
):
    """Entrena un modelo de regresión ('ridge' o 'random_forest')."""
    if tipo == "ridge":
        modelo = Ridge(alpha=1.0)
    elif tipo == "random_forest":
        modelo = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        raise ValueError("Tipo de modelo no soportado. Usa 'ridge' o 'random_forest'.")

    modelo.fit(X_train, y_train)
    return modelo


def predecir_regresion(modelo, X: pd.DataFrame) -> np.ndarray:
    """Genera predicciones de demanda a partir de un modelo de regresión entrenado."""
    return modelo.predict(X)


if __name__ == "__main__":
    from src.carga_datos import importar_csv

    df_raw = importar_csv("data/Dataset_Prevision_Demanda.csv")
    df_features = generar_caracteristicas_temporales(df_raw)
    X_train, X_test, y_train, y_test = dividir_train_test_temporal(df_features)

    modelo = entrenar_modelo_regresion(X_train, y_train, tipo="random_forest")
    predicciones = predecir_regresion(modelo, X_test)

    print(f"Entrenamiento: {len(X_train)} filas | Test: {len(X_test)} filas")
    print(f"Primeras 5 predicciones: {predicciones[:5].round(2)}")
    print(f"Primeros 5 valores reales: {y_test.values[:5].round(2)}")