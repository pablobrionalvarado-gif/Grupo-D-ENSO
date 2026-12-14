"""Tests de guardado y carga de modelos (HU #3, tarea #38.5 del plan de pruebas).

Cubren el ciclo completo: guardar un modelo con su información, recuperarlo
desde disco, comprobar que sigue prediciendo igual y manejar archivos no
válidos o corruptos sin que la aplicación falle.
"""

import pickle

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.cargar_modelo import (
    ErrorCargaModelo,
    cargar_modelo,
    elegir_archivo,
    listar_modelos,
    menu_cargar_modelo,
)
from src.guardar_modelo import guardar_modelo

X = np.array([[1.0], [2.0], [3.0], [4.0]])
Y = np.array([10.0, 20.0, 30.0, 40.0])


@pytest.fixture
def modelo():
    """Un modelo sencillo ya entrenado."""
    return LinearRegression().fit(X, Y)


@pytest.fixture
def ruta_guardada(tmp_path, modelo):
    """Guarda el modelo con guardar_modelo() y devuelve la ruta."""
    return guardar_modelo(
        modelo=modelo,
        ruta_archivo=str(tmp_path / "models" / "regresion.joblib"),
        nombre_metodo="LinearRegression",
        hiperparametros={"fit_intercept": True},
        paso_temporal="5min",
        variable="demanda_real",
        metricas={"MAE": 1.5, "RMSE": 2.0, "MAPE": 0.3},
    )


def respuestas(*valores):
    """Simula lo que el usuario escribe en consola, en orden."""
    iterador = iter(valores)
    return lambda _mensaje: next(iterador)


# ------------------------------------------------------------------ Guardar


def test_guardar_crea_el_archivo(ruta_guardada):
    assert ruta_guardada.endswith(".joblib")
    assert joblib.load(ruta_guardada)["metodo"]["nombre"] == "LinearRegression"


def test_guardar_anade_extension_si_falta(tmp_path, modelo):
    ruta = guardar_modelo(modelo, str(tmp_path / "sin_extension"), "LR", {}, "5min", "demanda_real", {"MAE": 1})
    assert ruta.endswith("sin_extension.joblib")


def test_guardar_none_da_error(tmp_path):
    with pytest.raises(ValueError):
        guardar_modelo(None, str(tmp_path / "m.joblib"), "LR", {}, "5min", "demanda_real", {})


# ------------------------------------------------------------------- Cargar


def test_cargar_recupera_toda_la_informacion(ruta_guardada):
    paquete = cargar_modelo(ruta_guardada)
    assert paquete["descripcion"] == {"paso_temporal": "5min", "variable": "demanda_real"}
    assert paquete["metodo"]["hiperparametros"] == {"fit_intercept": True}
    assert paquete["metricas"]["MAE"] == 1.5


def test_modelo_cargado_predice_igual_que_el_original(ruta_guardada, modelo):
    cargado = cargar_modelo(ruta_guardada)["modelo"]
    nuevos = np.array([[5.0], [6.0]])
    np.testing.assert_allclose(cargado.predict(nuevos), modelo.predict(nuevos))


def test_cargar_archivo_pkl(tmp_path, modelo):
    ruta = tmp_path / "modelo.pkl"
    paquete = {
        "modelo": modelo,
        "descripcion": {"paso_temporal": "5min", "variable": "demanda_real"},
        "metodo": {"nombre": "LR", "hiperparametros": {}},
        "metricas": {"MAE": 1.0},
    }
    with open(ruta, "wb") as f:
        pickle.dump(paquete, f)
    assert cargar_modelo(str(ruta))["metodo"]["nombre"] == "LR"


def test_error_si_archivo_no_existe():
    with pytest.raises(ErrorCargaModelo, match="no existe"):
        cargar_modelo("models/no_existe.joblib")


def test_error_si_extension_no_valida(tmp_path):
    ruta = tmp_path / "modelo.txt"
    ruta.write_text("hola")
    with pytest.raises(ErrorCargaModelo, match="Formato no válido"):
        cargar_modelo(str(ruta))


def test_error_si_archivo_vacio(tmp_path):
    ruta = tmp_path / "vacio.joblib"
    ruta.write_bytes(b"")
    with pytest.raises(ErrorCargaModelo, match="vacío"):
        cargar_modelo(str(ruta))


def test_error_si_archivo_corrupto(tmp_path):
    ruta = tmp_path / "corrupto.pkl"
    ruta.write_bytes(b"esto no es un modelo")
    with pytest.raises(ErrorCargaModelo, match="corrupto"):
        cargar_modelo(str(ruta))


def test_error_si_no_es_un_paquete(tmp_path, modelo):
    ruta = tmp_path / "solo_modelo.joblib"
    joblib.dump(modelo, ruta)  # el modelo solo, sin diccionario
    with pytest.raises(ErrorCargaModelo, match="formato"):
        cargar_modelo(str(ruta))


def test_error_si_faltan_datos_en_el_paquete(tmp_path, modelo):
    ruta = tmp_path / "incompleto.joblib"
    joblib.dump({"modelo": modelo, "metricas": {}}, ruta)
    with pytest.raises(ErrorCargaModelo, match="faltan datos"):
        cargar_modelo(str(ruta))


def test_error_si_formato_antiguo(tmp_path, modelo):
    ruta = tmp_path / "antiguo.joblib"
    joblib.dump({"modelo": modelo, "descripcion": "texto", "metodo": "LR", "metricas": {}}, ruta)
    with pytest.raises(ErrorCargaModelo, match="formato esperado"):
        cargar_modelo(str(ruta))


def test_error_si_el_objeto_no_predice(tmp_path):
    ruta = tmp_path / "no_modelo.joblib"
    joblib.dump(
        {"modelo": "no soy un modelo", "descripcion": {}, "metodo": {}, "metricas": {}},
        ruta,
    )
    with pytest.raises(ErrorCargaModelo, match="no es un modelo predictivo"):
        cargar_modelo(str(ruta))


# ------------------------------------------------------- Menú de consola


def test_listar_modelos_solo_joblib_y_pkl(tmp_path):
    for nombre in ("a.joblib", "b.pkl", "c.txt"):
        (tmp_path / nombre).write_bytes(b"x")
    nombres = [p.split("/")[-1].split("\\")[-1] for p in listar_modelos(str(tmp_path))]
    assert nombres == ["a.joblib", "b.pkl"]


def test_listar_modelos_carpeta_inexistente(tmp_path):
    assert listar_modelos(str(tmp_path / "no_existe")) == []


def test_elegir_archivo_por_numero(tmp_path, ruta_guardada):
    carpeta = str(tmp_path / "models")
    assert elegir_archivo(carpeta, respuestas("1")) == ruta_guardada


def test_elegir_archivo_escribiendo_ruta(tmp_path, ruta_guardada):
    carpeta = str(tmp_path / "models")
    assert elegir_archivo(carpeta, respuestas("0", "otra/ruta.joblib")) == "otra/ruta.joblib"


def test_menu_carga_y_muestra_informacion(tmp_path, ruta_guardada, capsys):
    paquete = menu_cargar_modelo(str(tmp_path / "models"), respuestas("1"))
    assert paquete is not None
    salida = capsys.readouterr().out
    assert "recuperado correctamente" in salida
    assert "MODELO CARGADO" in salida
    assert "demanda_real" in salida


def test_menu_reintenta_tras_un_error(tmp_path, ruta_guardada, capsys):
    # 1º intento: ruta que no existe -> error -> el usuario reintenta -> elige el modelo bueno
    paquete = menu_cargar_modelo(str(tmp_path / "models"), respuestas("0", "mala.joblib", "s", "1"))
    assert paquete is not None
    salida = capsys.readouterr().out
    assert "Error" in salida
    assert "recuperado correctamente" in salida


def test_menu_cancela_si_no_quiere_reintentar(tmp_path, ruta_guardada, capsys):
    paquete = menu_cargar_modelo(str(tmp_path / "models"), respuestas("0", "mala.joblib", "n"))
    assert paquete is None
    assert "cancelada" in capsys.readouterr().out