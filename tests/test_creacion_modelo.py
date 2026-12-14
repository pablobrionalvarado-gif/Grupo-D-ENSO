"""Tests de creación, evaluación, gráfica e información del modelo (HU #4, tareas 4.6-4.9)."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.creacion_modelo import (
    TIPOS_MODELO,
    ErrorCreacionModelo,
    columnas_entrada_disponibles,
    crear_modelo,
    evaluar_modelo,
    grafica_prediccion,
    secciones_info,
)


def datos_demanda(dias: int = 4) -> pd.DataFrame:
    """Demanda sintética cada 5 minutos con ciclo diario."""
    indice = pd.date_range("2025-01-01", periods=288 * dias, freq="5min", name="fecha")
    t = np.arange(len(indice))
    valores = 27000 + 3000 * np.sin(2 * np.pi * t / 288) + np.random.default_rng(0).normal(0, 100, len(t))
    return pd.DataFrame({"demanda_real": valores}, index=indice)


@pytest.fixture
def train_test():
    datos = datos_demanda()
    return datos.iloc[: 288 * 3], datos.iloc[288 * 3:]


# ---------------------------------------------------------------- 4.6 Crear


@pytest.mark.parametrize("tipo", list(TIPOS_MODELO))
def test_crea_todos_los_tipos_de_modelo(train_test, tipo):
    train, _ = train_test
    paquete = crear_modelo(train, tipo)
    assert hasattr(paquete["modelo"], "predict")
    assert paquete["metodo"]["nombre"] == TIPOS_MODELO[tipo]
    assert paquete["descripcion"]["paso_temporal"] == "5 min"
    assert paquete["descripcion"]["variable"] == "demanda_real"


def test_regresion_con_columnas_elegidas(train_test):
    train, _ = train_test
    paquete = crear_modelo(train, "ridge", columnas_entrada=["hora", "lag_1"])
    assert paquete["descripcion"]["columnas_entrada"] == ["hora", "lag_1"]


def test_columnas_disponibles_no_incluyen_la_salida():
    columnas = columnas_entrada_disponibles()
    assert "demanda_real" not in columnas
    assert "hora" in columnas


def test_tipo_no_valido_da_error(train_test):
    with pytest.raises(ErrorCreacionModelo, match="Tipo de modelo no válido"):
        crear_modelo(train_test[0], "red_neuronal")


def test_columna_de_entrada_no_valida_da_error(train_test):
    with pytest.raises(ErrorCreacionModelo, match="Columnas de entrada no válidas"):
        crear_modelo(train_test[0], "ridge", columnas_entrada=["inventada"])


def test_train_vacio_da_error():
    vacio = datos_demanda().iloc[0:0]
    with pytest.raises(ErrorCreacionModelo, match="vacío"):
        crear_modelo(vacio, "ridge")


def test_datos_con_inexistentes_dan_error(train_test):
    train = train_test[0].copy()
    train.iloc[5, 0] = np.nan
    with pytest.raises(ErrorCreacionModelo, match="inconsistentes"):
        crear_modelo(train, "ridge")


def test_holt_winters_con_pocos_datos_da_error():
    with pytest.raises(ErrorCreacionModelo, match="al menos 2 días"):
        crear_modelo(datos_demanda(dias=1), "holt_winters")


# -------------------------------------------------------------- 4.7 Evaluar


@pytest.mark.parametrize("tipo", ["ridge", "holt_winters"])
def test_evaluar_devuelve_prediccion_para_todo_el_test(train_test, tipo):
    train, test = train_test
    paquete = crear_modelo(train, tipo)
    predicciones, metricas = evaluar_modelo(paquete, train, test)
    assert len(predicciones) == len(test)
    assert set(metricas) == {"MAE", "RMSE", "MAPE"}
    assert paquete["metricas"] == metricas  # quedan guardadas en el paquete


def test_modelo_razonable_tiene_error_bajo(train_test):
    train, test = train_test
    paquete = crear_modelo(train, "ridge")
    _, metricas = evaluar_modelo(paquete, train, test)
    assert metricas["MAPE"] < 5  # menos de un 5 % de error en datos sintéticos


def test_evaluar_con_test_vacio_da_error(train_test):
    train, test = train_test
    paquete = crear_modelo(train, "ridge")
    with pytest.raises(ErrorCreacionModelo, match="vacío"):
        evaluar_modelo(paquete, train, test.iloc[0:0])


# ------------------------------------------------------------- 4.8 Gráfica


def test_grafica_tiene_curva_y_puntos(train_test):
    train, test = train_test
    paquete = crear_modelo(train, "ridge")
    predicciones, _ = evaluar_modelo(paquete, train, test)
    figura = grafica_prediccion(test, predicciones)
    assert isinstance(figura, Figure)
    ax = figura.axes[0]
    assert len(ax.lines) == 1  # curva predicha
    assert len(ax.collections) == 1  # puntos observados


# --------------------------------------------------------- 4.9 Información


def test_secciones_info_tiene_las_tres_ventanas(train_test):
    train, test = train_test
    paquete = crear_modelo(train, "random_forest")
    evaluar_modelo(paquete, train, test)
    secciones = secciones_info(paquete)
    assert list(secciones) == ["Descripción del modelo", "Método predictivo", "Métrica general"]
    assert "5 min" in secciones["Descripción del modelo"]
    assert "n_estimators" in secciones["Método predictivo"]
    assert "MAPE" in secciones["Métrica general"]


def test_secciones_info_sin_evaluar(train_test):
    paquete = crear_modelo(train_test[0], "ridge")
    assert "todavía no se ha evaluado" in secciones_info(paquete)["Métrica general"]


def test_paquete_compatible_con_cargar_modelo(tmp_path, train_test):
    """El modelo creado se puede guardar y volver a cargar con las funciones existentes."""
    import joblib

    from src.cargar_modelo import cargar_modelo

    train, test = train_test
    paquete = crear_modelo(train, "ridge")
    evaluar_modelo(paquete, train, test)
    ruta = tmp_path / "modelo.joblib"
    joblib.dump(paquete, ruta)
    assert cargar_modelo(str(ruta))["metodo"]["nombre"] == "Regresión Ridge"