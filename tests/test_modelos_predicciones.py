"""Tests automatizados con pytest para modelos predictivos, predicciones y métricas (HU #4 - Tarea #42)."""

import numpy as np
import pandas as pd
import pytest

from src.metricas import calcular_metricas, mae, mape, rmse
from src.modelo_regresion import (
    dividir_train_test_temporal,
    entrenar_modelo_regresion,
    generar_caracteristicas_temporales,
    predecir_regresion,
)
from src.modelo_series_temporales import (
    entrenar_arima,
    entrenar_suavizado_exponencial,
    predecir_serie_temporal,
    preparar_serie_temporal,
)


@pytest.fixture
def df_demanda_sintetica() -> pd.DataFrame:
    """Genera una serie horaria sintética realista de 10 días (240 puntos) con patrón diario."""
    fechas = pd.date_range(start="2026-01-01 00:00:00", periods=240, freq="1h", name="fecha")
    horas = np.arange(240)
    demanda = 30000.0 + 4000.0 * np.sin(2 * np.pi * horas / 24) + np.linspace(0, 500, 240)
    return pd.DataFrame({"demanda_real": demanda}, index=fechas)


# ==============================================================================
# 1. TESTS POSITIVOS — MODELOS DE REGRESIÓN
# ==============================================================================


@pytest.mark.parametrize("tipo_modelo", ["ridge", "random_forest"])
def test_regresion_entrenamiento_y_prediccion_ok(df_demanda_sintetica, tipo_modelo):
    """CP-07: Verifica que Ridge y Random Forest entrenan y predicen correctamente."""
    df_feat = generar_caracteristicas_temporales(df_demanda_sintetica)
    X_train, X_test, y_train, y_test = dividir_train_test_temporal(df_feat, proporcion_test=0.2)

    modelo = entrenar_modelo_regresion(X_train, y_train, tipo=tipo_modelo)
    predicciones = predecir_regresion(modelo, X_test)

    assert isinstance(predicciones, np.ndarray)
    assert predicciones.shape == (len(X_test),)
    assert not np.isnan(predicciones).any()
    assert (predicciones > 0).all()


# ==============================================================================
# 2. TESTS POSITIVOS — MODELOS DE SERIES TEMPORALES (HOLT-WINTERS Y ARIMA)
# ==============================================================================


def test_suavizado_exponencial_y_prediccion_ok(df_demanda_sintetica):
    """CP-08a: Verifica el entrenamiento y predicción a 24 pasos con Holt-Winters."""
    serie = preparar_serie_temporal(df_demanda_sintetica)
    train = serie.iloc[:-24]

    modelo_hw = entrenar_suavizado_exponencial(train, periodo_estacional=24)
    pred_hw = predecir_serie_temporal(modelo_hw, pasos=24)

    assert isinstance(pred_hw, np.ndarray)
    assert pred_hw.shape == (24,)
    assert np.isfinite(pred_hw).all()


def test_arima_y_prediccion_ok(df_demanda_sintetica):
    """CP-08b: Verifica el entrenamiento y predicción a 24 pasos con ARIMA."""
    serie = preparar_serie_temporal(df_demanda_sintetica)
    train = serie.iloc[:-24]

    modelo_arima = entrenar_arima(train, orden=(2, 1, 2))
    pred_arima = predecir_serie_temporal(modelo_arima, pasos=24)

    assert isinstance(pred_arima, np.ndarray)
    assert pred_arima.shape == (24,)
    assert np.isfinite(pred_arima).all()


# ==============================================================================
# 3. TESTS POSITIVOS — MÉTRICAS DE EVALUACIÓN
# ==============================================================================


def test_calcular_metricas_ok():
    """CP-11: Verifica que MAE, RMSE y MAPE devuelven valores exactos en casos válidos."""
    y_real = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])

    metricas = calcular_metricas(y_real, y_pred)

    assert set(metricas.keys()) == {"MAE", "RMSE", "MAPE"}
    assert metricas["MAE"] == pytest.approx(20.0 / 3.0)
    assert metricas["RMSE"] == pytest.approx(np.sqrt(200.0 / 3.0))
    assert metricas["MAPE"] == pytest.approx((10.0 + 5.0 + 0.0) / 3.0)


# ==============================================================================
# 4. TESTS NEGATIVOS — DATOS INCORRECTOS Y ERRORES CONTROLADOS
# ==============================================================================


def test_regresion_sin_columna_demanda_lanza_error():
    """CP-09a: Debe fallar si falta la columna 'demanda_real'."""
    fechas = pd.date_range("2026-01-01", periods=50, freq="1h")
    df_invalido = pd.DataFrame({"otra_columna": np.ones(50)}, index=fechas)

    with pytest.raises(ValueError, match="demanda_real"):
        generar_caracteristicas_temporales(df_invalido)


def test_regresion_indice_no_temporal_lanza_error():
    """CP-09b: Debe fallar si el índice del DataFrame no es DatetimeIndex."""
    df_sin_fechas = pd.DataFrame({"demanda_real": np.ones(50)})

    with pytest.raises(ValueError, match="DatetimeIndex"):
        generar_caracteristicas_temporales(df_sin_fechas)


def test_regresion_tipo_modelo_invalido_lanza_error(df_demanda_sintetica):
    """CP-09c: Debe fallar si se pide un algoritmo no soportado."""
    df_feat = generar_caracteristicas_temporales(df_demanda_sintetica)
    X_train, _, y_train, _ = dividir_train_test_temporal(df_feat)

    with pytest.raises(ValueError, match="no soportado"):
        entrenar_modelo_regresion(X_train, y_train, tipo="modelo_inexistente")


def test_dividir_train_test_proporcion_invalida_lanza_error(df_demanda_sintetica):
    """CP-09d: Debe fallar si proporcion_test está fuera de (0, 1)."""
    df_feat = generar_caracteristicas_temporales(df_demanda_sintetica)

    with pytest.raises(ValueError, match="proporcion_test"):
        dividir_train_test_temporal(df_feat, proporcion_test=1.5)


def test_serie_temporal_pasos_invalidos_lanza_error(df_demanda_sintetica):
    """CP-10a: Debe fallar si se solicita predecir 0 o pasos negativos."""
    serie = preparar_serie_temporal(df_demanda_sintetica)
    modelo_arima = entrenar_arima(serie.iloc[:-24], orden=(1, 1, 1))

    with pytest.raises(ValueError, match="mayor que 0"):
        predecir_serie_temporal(modelo_arima, pasos=0)


def test_metricas_tamano_distinto_o_nan_lanza_error():
    """CP-10b: Debe fallar si y_real e y_pred tienen distinta longitud o contienen NaN."""
    with pytest.raises(ValueError, match="distinto tamaño"):
        calcular_metricas([100.0, 200.0], [100.0])

    with pytest.raises(ValueError, match="NaN"):
        mae([100.0, np.nan], [100.0, 200.0])

    with pytest.raises(ValueError, match="todos los valores reales son 0"):
        mape([0.0, 0.0], [10.0, 20.0])