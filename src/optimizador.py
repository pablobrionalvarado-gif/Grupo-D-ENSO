from dataclasses import dataclass
from typing import Any, Callable
import numpy as np
import pandas as pd


@dataclass
class ResultadoVentana:
    indice: int
    n_train: int
    n_val: int
    n_test: int
    mejores_params: dict[str, Any]
    metrica_val: float
    metrica_test: float


@dataclass
class ResultadoOptimizacion:
    ventanas: list[ResultadoVentana]
    metrica_general: float
    mejores_params_globales: dict[str, Any]
    modelo_optimizado: Any


def generar_ventanas_incrementales(
    df: pd.DataFrame,
    n_train_inicial: int,
    n_val: int,
    n_test: int,
    paso: int | None = None,
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("El DataFrame debe tener índice temporal ordenado.")
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    paso_avance = n_test if paso is None else paso
    if min(n_train_inicial, n_val, n_test, paso_avance) <= 0:
        raise ValueError("Los tamaños de ventana y el avance deben ser mayores que 0.")

    min_requerido = n_train_inicial + n_val + n_test
    if len(df) < min_requerido:
        raise ValueError(
            f"Datos insuficientes para una separación inicial: hay {len(df)} filas "
            f"y se requieren al menos {min_requerido}."
        )

    ventanas = []
    fin_train = n_train_inicial
    while fin_train + n_val + n_test <= len(df):
        train_df = df.iloc[:fin_train]
        val_df = df.iloc[fin_train : fin_train + n_val]
        test_df = df.iloc[fin_train + n_val : fin_train + n_val + n_test]
        ventanas.append((train_df, val_df, test_df))
        fin_train += paso_avance

    return ventanas


def optimizar_modelo_incremental(
    df: pd.DataFrame,
    modelo_base: Any,
    grid_params: list[dict[str, Any]],
    entrenar_evaluar_fn: Callable[[Any, dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame], tuple[Any, float, float]],
    n_train_inicial: int,
    n_val: int,
    n_test: int,
    paso: int | None = None,
    minimizar: bool = True,
) -> ResultadoOptimizacion:
    if modelo_base is None:
        raise ValueError("No hay ningún modelo disponible para optimizar.")
    if not grid_params:
        raise ValueError("La rejilla de hiperparámetros está vacía.")

    ventanas = generar_ventanas_incrementales(df, n_train_inicial, n_val, n_test, paso)
    resultados: list[ResultadoVentana] = []
    mejor_modelo = modelo_base
    mejores_params_global = grid_params[0]
    mejor_val_global = float("inf") if minimizar else float("-inf")

    for idx, (train_df, val_df, test_df) in enumerate(ventanas, start=1):
        mejor_candidato = None
        mejor_params_v = None
        mejor_val_v = float("inf") if minimizar else float("-inf")
        mejor_test_v = float("nan")

        for params in grid_params:
            modelo_candidato, val_metric, test_metric = entrenar_evaluar_fn(
                modelo_base, params, train_df, val_df, test_df
            )
            es_mejor = (val_metric < mejor_val_v) if minimizar else (val_metric > mejor_val_v)
            if es_mejor:
                mejor_val_v = val_metric
                mejor_test_v = test_metric
                mejor_params_v = params
                mejor_candidato = modelo_candidato

        resultados.append(
            ResultadoVentana(
                indice=idx,
                n_train=len(train_df),
                n_val=len(val_df),
                n_test=len(test_df),
                mejores_params=mejor_params_v or {},
                metrica_val=mejor_val_v,
                metrica_test=mejor_test_v,
            )
        )

        es_mejor_global = (mejor_val_v < mejor_val_global) if minimizar else (mejor_val_v > mejor_val_global)
        if es_mejor_global and mejor_candidato is not None:
            mejor_val_global = mejor_val_v
            mejores_params_global = mejor_params_v or {}
            mejor_modelo = mejor_candidato

    metrica_general = float(np.mean([r.metrica_test for r in resultados]))
    return ResultadoOptimizacion(
        ventanas=resultados,
        metrica_general=metrica_general,
        mejores_params_globales=mejores_params_global,
        modelo_optimizado=mejor_modelo,
    )