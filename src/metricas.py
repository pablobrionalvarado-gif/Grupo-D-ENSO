"""Métricas de evaluación para modelos de predicción de series temporales.

HU #2, tarea #24.
"""
import numpy as np


def _validar(y_real, y_pred):
    """Convierte a arrays y comprueba que son comparables."""
    y_real = np.asarray(y_real, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_real.shape != y_pred.shape:
        raise ValueError(
            f"Las series tienen distinto tamaño: {y_real.shape} vs {y_pred.shape}"
        )
    if y_real.size == 0:
        raise ValueError("Las series no pueden estar vacías")
    if np.isnan(y_real).any() or np.isnan(y_pred).any():
        raise ValueError("Las series contienen valores NaN")
    return y_real, y_pred


def mae(y_real, y_pred) -> float:
    """Error absoluto medio."""
    y_real, y_pred = _validar(y_real, y_pred)
    return float(np.mean(np.abs(y_real - y_pred)))


def rmse(y_real, y_pred) -> float:
    """Raíz del error cuadrático medio."""
    y_real, y_pred = _validar(y_real, y_pred)
    return float(np.sqrt(np.mean((y_real - y_pred) ** 2)))


def mape(y_real, y_pred) -> float:
    """Error porcentual absoluto medio (en %).

    Los puntos donde y_real es 0 se excluyen para evitar dividir entre cero.
    """
    y_real, y_pred = _validar(y_real, y_pred)
    mascara = y_real != 0
    if not mascara.any():
        raise ValueError("MAPE no definido: todos los valores reales son 0")
    return float(
        np.mean(np.abs((y_real[mascara] - y_pred[mascara]) / y_real[mascara])) * 100
    )


def calcular_metricas(y_real, y_pred) -> dict:
    """Devuelve las tres métricas en un diccionario.

    Este formato encaja con la clave "metricas" del paquete que se guarda
    en la HU #3.
    """
    return {
        "MAE": mae(y_real, y_pred),
        "RMSE": rmse(y_real, y_pred),
        "MAPE": mape(y_real, y_pred),
    }