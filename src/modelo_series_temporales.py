"""Modelos de series temporales (Suavizado Exponencial y ARIMA) para previsión de demanda (HU #2 - Tarea #23)."""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def preparar_serie_temporal(df: pd.DataFrame) -> pd.Series:
    """Extrae la serie de demanda real rellenando huecos puntuales mediante interpolación."""
    if "demanda_real" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'demanda_real'.")
    serie = df["demanda_real"].astype(float).interpolate(method="linear").bfill().ffill()
    return serie


def entrenar_suavizado_exponencial(
    serie_train: pd.Series,
    periodo_estacional: int = 24,
):
    """Entrena un modelo de Suavizado Exponencial Triple (Holt-Winters) con estacionalidad diaria."""
    modelo = ExponentialSmoothing(
        serie_train,
        trend="add",
        seasonal="add",
        seasonal_periods=periodo_estacional,
    )
    return modelo.fit(optimized=True)


def entrenar_arima(
    serie_train: pd.Series,
    orden: tuple[int, int, int] = (2, 1, 2),
):
    """Entrena un modelo ARIMA(p, d, q) sobre la serie de demanda eléctrica."""
    modelo = ARIMA(serie_train, order=orden)
    return modelo.fit()


def predecir_serie_temporal(modelo_ajustado, pasos: int = 24) -> np.ndarray:
    """Genera predicciones a 'pasos' horizontes futuros a partir de un modelo ajustado."""
    if pasos <= 0:
        raise ValueError("El número de pasos a predecir debe ser mayor que 0.")
    prediccion = modelo_ajustado.forecast(steps=pasos)
    return np.asarray(prediccion, dtype=float)


if __name__ == "__main__":
    from src.carga_datos import importar_csv

    df_raw = importar_csv("data/Dataset_Prevision_Demanda.csv")
    serie = preparar_serie_temporal(df_raw)

    # Usamos una ventana reciente de 30 días para entrenar rápido y las últimas 24 h para validar
    train = serie.iloc[-24 * 30 : -24]
    test = serie.iloc[-24:]

    modelo_hw = entrenar_suavizado_exponencial(train, periodo_estacional=24)
    pred_hw = predecir_serie_temporal(modelo_hw, pasos=24)

    modelo_arima = entrenar_arima(train, orden=(2, 1, 2))
    pred_arima = predecir_serie_temporal(modelo_arima, pasos=24)

    print("Primeras 5 predicciones Holt-Winters:", pred_hw[:5].round(2))
    print("Primeras 5 predicciones ARIMA:        ", pred_arima[:5].round(2))
    print("Primeros 5 valores reales:            ", test.values[:5].round(2))