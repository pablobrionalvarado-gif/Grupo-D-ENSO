"""Tests del preprocesado, la separación y el flujo completo de datos (tarea #38.3).

Completan test_preprocesado.py y test_separacion.py con:
- Casos negativos que faltaban (opciones no válidas, datos vacíos, valores erróneos...).
- Pruebas de integración del recorrido completo que hace el usuario:
  importar CSV -> detectar inexistentes -> preprocesar -> separar en train/test.
"""

import os

import numpy as np
import pandas as pd
import pytest

from src.carga_datos import detectar_inexistentes, importar_csv
from src.preprocesado import (
    ErrorPreprocesado,
    aplicar_tratamiento,
    eliminar_filas,
    menu_preprocesado,
    rellenar_constante,
    rellenar_ventana,
)
from src.separacion import ErrorSeparacion, menu_separacion, parsear_ventana, separar_train_test

DATASET_OFICIAL = "data/Dataset_Prevision_Demanda.csv"


def serie(valores, inicio="2025-01-01", freq="5min") -> pd.DataFrame:
    """Crea un DataFrame de demanda con índice temporal."""
    indice = pd.date_range(inicio, periods=len(valores), freq=freq, name="fecha")
    return pd.DataFrame({"demanda_real": valores}, index=indice)


def respuestas(*valores):
    """Simula lo que el usuario escribe en consola, en orden."""
    iterador = iter(valores)
    return lambda _mensaje: next(iterador)


# ------------------------------------------------- Preprocesado: negativos


def test_eliminar_filas_si_todo_es_nan_da_error():
    with pytest.raises(ErrorPreprocesado, match="no queda ningún dato"):
        eliminar_filas(serie([np.nan, np.nan, np.nan]))


def test_estadistico_no_valido_da_error():
    with pytest.raises(ErrorPreprocesado):
        rellenar_ventana(serie([1.0, np.nan, 3.0]), "moda", "1h")


def test_opcion_de_tratamiento_no_valida_da_error():
    with pytest.raises(ErrorPreprocesado, match="Opción no válida"):
        aplicar_tratamiento(serie([1.0, np.nan]), "9")


def test_rellenar_constante_sin_valor_da_error():
    with pytest.raises(ErrorPreprocesado, match="Falta el valor"):
        aplicar_tratamiento(serie([1.0, np.nan]), "4")


def test_rellenar_constante_pone_el_valor_indicado():
    resultado = rellenar_constante(serie([1.0, np.nan, 3.0]), 99.0)
    assert resultado["demanda_real"].tolist() == [1.0, 99.0, 3.0]


def test_media_de_ventana_usa_los_vecinos():
    resultado = rellenar_ventana(serie([10.0, np.nan, 30.0]), "media", "15min")
    assert resultado["demanda_real"].iloc[1] == pytest.approx(20.0)


def test_menu_sin_inexistentes_no_cambia_nada(capsys):
    datos = serie([1.0, 2.0, 3.0])
    resultado = menu_preprocesado(datos, respuestas())  # no debe preguntar nada
    pd.testing.assert_frame_equal(resultado, datos)
    assert "no es necesario preprocesar" in capsys.readouterr().out


def test_menu_valor_constante_no_numerico_permite_reintentar(capsys):
    # Escribe "abc" como constante -> error -> elige eliminar filas y confirma
    resultado = menu_preprocesado(serie([1.0, np.nan, 3.0]), respuestas("4", "abc", "1", "s"))
    assert len(resultado) == 2
    salida = capsys.readouterr().out
    assert "no es un número válido" in salida
    assert "completado con éxito" in salida


def test_menu_acepta_coma_decimal_en_la_constante():
    resultado = menu_preprocesado(serie([1.0, np.nan]), respuestas("4", "2,5", "s"))
    assert resultado["demanda_real"].iloc[1] == 2.5


def test_menu_cancelar_devuelve_none(capsys):
    assert menu_preprocesado(serie([1.0, np.nan]), respuestas("0")) is None
    assert "cancelado" in capsys.readouterr().out


# --------------------------------------------------- Separación: negativos


def test_separar_sin_datos_da_error():
    vacio = serie([]).astype(float)
    with pytest.raises(ErrorSeparacion, match="No hay datos"):
        separar_train_test(vacio, pd.DateOffset(days=1))


def test_separar_con_inexistentes_da_error():
    with pytest.raises(ErrorSeparacion, match="preprocesado"):
        separar_train_test(serie([1.0, np.nan, 3.0]), pd.DateOffset(minutes=5))


def test_test_que_ocupa_todo_deja_train_vacio_y_da_error():
    datos = serie(np.arange(12.0))  # 1 hora de datos
    with pytest.raises(ErrorSeparacion, match="No hay datos suficientes"):
        separar_train_test(datos, pd.DateOffset(hours=1))


def test_ventana_train_concreta_es_contigua_al_test():
    datos = serie(np.arange(288.0 * 3))  # 3 días cada 5 min
    train, test = separar_train_test(datos, pd.DateOffset(days=1), pd.DateOffset(days=1))
    assert len(train) == 288 and len(test) == 288
    assert train.index.max() + pd.Timedelta(minutes=5) == test.index.min()  # sin huecos


def test_ventana_con_numero_negativo_no_es_valida():
    with pytest.raises(ErrorSeparacion):
        parsear_ventana("-1 mes")


def test_menu_separacion_enter_usa_todos_los_datos_anteriores(capsys):
    datos = serie(np.arange(288.0 * 3))
    train, test = menu_separacion(datos, respuestas("1 dia", ""))
    assert len(train) + len(test) == len(datos)
    assert "Separación realizada correctamente" in capsys.readouterr().out


# ------------------------------------------------------- Integración


def test_flujo_completo_con_huecos(tmp_path, capsys):
    """CSV con huecos -> detección -> rellenar con media -> separar."""
    indice = pd.date_range("2025-01-01", periods=288 * 3, freq="5min")
    valores = 25000 + 1000 * np.sin(np.arange(len(indice)) / 20)
    df = pd.DataFrame({"fecha": indice.strftime("%Y-%m-%d %H:%M"), "demanda_real": valores.round(0)})
    df.loc[[10, 11], "demanda_real"] = np.nan  # celdas vacías
    df = df.drop(index=[50, 51, 52])  # pasos temporales que faltan
    ruta = tmp_path / "con_huecos.csv"
    df.to_csv(ruta, index=False)

    datos = importar_csv(str(ruta))
    datos, n_inexistentes = detectar_inexistentes(datos)
    assert n_inexistentes == 5

    datos = menu_preprocesado(datos, respuestas("2", "1h", "s"))
    assert datos["demanda_real"].isna().sum() == 0
    assert len(datos) == 288 * 3  # los pasos que faltaban se han recuperado

    train, test = separar_train_test(datos, pd.DateOffset(days=1))
    assert len(train) + len(test) == len(datos)
    assert train.index.max() < test.index.min()


@pytest.mark.skipif(not os.path.exists(DATASET_OFICIAL), reason="Dataset oficial no disponible")
def test_flujo_completo_con_dataset_oficial():
    """Ejemplo de la HU #2: 13 meses -> 12 de entrenamiento y el último de test."""
    datos = importar_csv(DATASET_OFICIAL)
    datos, n_inexistentes = detectar_inexistentes(datos)
    datos = menu_preprocesado(datos, respuestas())  # el dataset oficial no tiene huecos
    assert n_inexistentes == 0

    train, test = separar_train_test(datos, parsear_ventana("1 mes"), parsear_ventana("12 meses"))
    assert test.index.min() == pd.Timestamp("2026-01-01 00:00")
    assert len(test) == 31 * 288  # enero de 2026 cada 5 minutos
    assert len(train) == 365 * 288  # todo 2025
    assert len(train) + len(test) == len(datos)