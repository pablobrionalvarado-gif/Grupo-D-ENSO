import pickle

import joblib
import pytest
from sklearn.linear_model import LinearRegression

from src.cargar_modelo import (
    CLAVES_OBLIGATORIAS,
    ErrorCargaModelo,
    cargar_modelo,
    listar_modelos,
    menu_cargar_modelo,
)


@pytest.fixture
def paquete():
    """Paquete con el formato acordado en src/cargar_modelo.py."""
    modelo = LinearRegression().fit([[0], [1], [2]], [0, 1, 2])
    return {
        "modelo": modelo,
        "nombre": "Regresión lineal",
        "descripcion": "Previsión de demanda a corto plazo",
        "variable": "demanda_real",
        "paso_temporal": "5 min",
        "hiperparametros": {"fit_intercept": True},
        "metricas": {"MAE": 1.0, "RMSE": 1.5, "MAPE": 0.8},
    }


@pytest.fixture
def carpeta(tmp_path, paquete):
    """Carpeta de modelos con un modelo válido."""
    joblib.dump(paquete, tmp_path / "regresion.joblib")
    return tmp_path


def respuestas(*textos):
    """Simula lo que escribe el usuario por consola."""
    iterador = iter(textos)
    return lambda _mensaje: next(iterador)


# ---------- cargar_modelo: errores de archivo ----------
def test_carga_joblib_y_el_modelo_funciona(carpeta):
    cargado = cargar_modelo(str(carpeta / "regresion.joblib"))
    assert set(CLAVES_OBLIGATORIAS) <= set(cargado)
    assert cargado["modelo"].predict([[3]])[0] == pytest.approx(3.0)


def test_carga_pkl(tmp_path, paquete):
    ruta = tmp_path / "modelo.pkl"
    with open(ruta, "wb") as f:
        pickle.dump(paquete, f)
    assert cargar_modelo(str(ruta))["nombre"] == "Regresión lineal"


def test_archivo_inexistente(tmp_path):
    with pytest.raises(ErrorCargaModelo, match="no existe"):
        cargar_modelo(str(tmp_path / "no_existe.joblib"))


def test_extension_no_valida(tmp_path):
    ruta = tmp_path / "modelo.txt"
    ruta.write_text("hola")
    with pytest.raises(ErrorCargaModelo, match="Formato no válido"):
        cargar_modelo(str(ruta))


def test_archivo_vacio(tmp_path):
    ruta = tmp_path / "vacio.joblib"
    ruta.write_bytes(b"")
    with pytest.raises(ErrorCargaModelo, match="vacío"):
        cargar_modelo(str(ruta))


def test_archivo_corrupto(tmp_path):
    ruta = tmp_path / "basura.joblib"
    ruta.write_bytes(b"esto no es un modelo \x00\x01\x02")
    with pytest.raises(ErrorCargaModelo, match="corrupto"):
        cargar_modelo(str(ruta))


def test_archivo_truncado(tmp_path, carpeta):
    datos = (carpeta / "regresion.joblib").read_bytes()
    ruta = tmp_path / "truncado.joblib"
    ruta.write_bytes(datos[: len(datos) // 2])
    with pytest.raises(ErrorCargaModelo, match="corrupto"):
        cargar_modelo(str(ruta))


def test_no_es_un_paquete(tmp_path):
    ruta = tmp_path / "lista.joblib"
    joblib.dump([1, 2, 3], ruta)
    with pytest.raises(ErrorCargaModelo, match="formato acordado"):
        cargar_modelo(str(ruta))


def test_faltan_claves(tmp_path, paquete):
    del paquete["metricas"]
    ruta = tmp_path / "incompleto.joblib"
    joblib.dump(paquete, ruta)
    with pytest.raises(ErrorCargaModelo, match="metricas"):
        cargar_modelo(str(ruta))


def test_objeto_sin_predict(tmp_path, paquete):
    paquete["modelo"] = "no soy un modelo"
    ruta = tmp_path / "raro.joblib"
    joblib.dump(paquete, ruta)
    with pytest.raises(ErrorCargaModelo, match="no es un modelo predictivo"):
        cargar_modelo(str(ruta))


# ---------- menu_cargar_modelo: reintento y confirmación ----------
def test_listar_modelos(carpeta):
    assert [r.split("/")[-1].split("\\")[-1] for r in listar_modelos(str(carpeta))] == ["regresion.joblib"]


def test_menu_elige_de_la_lista_y_confirma(carpeta, capsys):
    cargado = menu_cargar_modelo(str(carpeta), respuestas("1"))
    assert cargado["variable"] == "demanda_real"
    assert "recuperado correctamente" in capsys.readouterr().out


def test_menu_reintenta_tras_error(carpeta, capsys):
    # Primero escribe una ruta que no existe, acepta reintentar y luego elige el modelo 1.
    cargado = menu_cargar_modelo(str(carpeta), respuestas("0", "no_existe.joblib", "s", "1"))
    salida = capsys.readouterr().out
    assert cargado is not None
    assert "no existe" in salida and "recuperado correctamente" in salida


def test_menu_cancela_si_no_reintenta(carpeta, capsys):
    assert menu_cargar_modelo(str(carpeta), respuestas("0", "no_existe.joblib", "n")) is None
    assert "cancelada" in capsys.readouterr().out


def test_menu_con_archivo_corrupto_no_rompe_la_app(tmp_path, capsys):
    (tmp_path / "roto.joblib").write_bytes(b"\x00\x01")
    assert menu_cargar_modelo(str(tmp_path), respuestas("1", "n")) is None
    assert "corrupto" in capsys.readouterr().out