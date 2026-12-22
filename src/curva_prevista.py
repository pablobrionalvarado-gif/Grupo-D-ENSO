"""Generación de la curva de demanda prevista para toda la ventana temporal (Tarea #59)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.ventana_temporal import VentanaTemporal


def _seleccionar_variables_entrada(
    df_ventana: pd.DataFrame,
    columna_fecha: str,
    columnas_entrada: Sequence[str] | None = None,
    columnas_excluir: Sequence[str] = ("demanda_real", "demanda_programada", "demanda_prevista"),
) -> pd.DataFrame:
    """Obtiene la matriz X para modelos tabulares/regresión a partir del DataFrame."""
    if columnas_entrada is not None:
        faltantes = [c for c in columnas_entrada if c not in df_ventana.columns]
        if faltantes:
            raise ValueError(f"Faltan columnas de entrada en el CSV: {', '.join(faltantes)}.")
        return df_ventana[list(columnas_entrada)]

    excluir = {columna_fecha, *columnas_excluir}
    candidatas = [
        c
        for c in df_ventana.columns
        if c not in excluir and pd.api.types.is_numeric_dtype(df_ventana[c])
    ]
    if not candidatas:
        raise ValueError(
            "No se encontraron columnas numéricas de entrada para alimentar al modelo."
        )
    return df_ventana[candidatas]


def _predecir_con_modelo(
    modelo: Any,
    df_ventana: pd.DataFrame,
    columna_fecha: str,
    columnas_entrada: Sequence[str] | None = None,
) -> np.ndarray:
    """Ejecuta la predicción soportando modelos tabulares, de series temporales o funciones."""
    n_pasos = len(df_ventana)

    # 1. Modelos de series temporales (ej. statsmodels ARIMA / ExponentialSmoothing)
    if hasattr(modelo, "forecast") and callable(modelo.forecast):
        try:
            pred = modelo.forecast(steps=n_pasos)
            return np.asarray(pred, dtype=float).reshape(-1)
        except TypeError:
            pred = modelo.forecast(n_pasos)
            return np.asarray(pred, dtype=float).reshape(-1)

    # 2. Modelos tipo scikit-learn / wrapper con método predict()
    if hasattr(modelo, "predict") and callable(modelo.predict):
        X = _seleccionar_variables_entrada(
            df_ventana, columna_fecha=columna_fecha, columnas_entrada=columnas_entrada
        )
        pred = modelo.predict(X)
        return np.asarray(pred, dtype=float).reshape(-1)

    # 3. Funciones o callables directos
    if callable(modelo):
        pred = modelo(df_ventana)
        return np.asarray(pred, dtype=float).reshape(-1)

    raise TypeError(
        "El modelo proporcionado no expone un método compatible ('predict', 'forecast' o callable)."
    )


def generar_curva_prevista(
    modelo: Any,
    df_ventana: pd.DataFrame,
    ventana: VentanaTemporal | None = None,
    columna_fecha: str = "fecha",
    columnas_entrada: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Genera la curva de demanda prevista alineada con toda la ventana temporal."""
    if df_ventana is None or df_ventana.empty:
        raise ValueError("El DataFrame de la ventana está vacío.")

    col_fecha = ventana.columna_fecha if ventana is not None else columna_fecha
    if col_fecha not in df_ventana.columns:
        raise ValueError(f"La columna temporal '{col_fecha}' no existe en el DataFrame.")

    fechas = pd.DatetimeIndex(pd.to_datetime(df_ventana[col_fecha]))
    if ventana is not None and len(fechas) != ventana.num_pasos:
        raise ValueError(
            f"La longitud del DataFrame ({len(fechas)}) no coincide con la ventana temporal ({ventana.num_pasos})."
        )

    predicciones = _predecir_con_modelo(
        modelo=modelo,
        df_ventana=df_ventana,
        columna_fecha=col_fecha,
        columnas_entrada=columnas_entrada,
    )

    if len(predicciones) != len(fechas):
        raise ValueError(
            f"El modelo devolvió {len(predicciones)} valores, pero la ventana tiene {len(fechas)} pasos."
        )

    return pd.DataFrame(
        {
            "fecha": fechas,
            "demanda_prevista": predicciones,
        }
    )


if __name__ == "__main__":
    # Prueba rápida con un modelo ficticio sobre una ventana de 24 horas
    class ModeloDemo:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return 24000.0 + 100.0 * X["hora"].to_numpy()

    df_demo = pd.DataFrame(
        {
            "fecha": pd.date_range("2026-01-01", periods=24, freq="h"),
            "hora": list(range(24)),
            "demanda_real": [24100 + i * 95 for i in range(24)],
            "demanda_programada": [24050 + i * 98 for i in range(24)],
        }
    )
    curva = generar_curva_prevista(ModeloDemo(), df_demo, columnas_entrada=["hora"])
    print(curva.head())
    print(f"Total de puntos generados: {len(curva)}")
    