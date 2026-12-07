import numpy as np
import pandas as pd
import pytest

from src.preprocesado import (
    COLUMNA,
    ErrorPreprocesado,
    aplicar_tratamiento,
    contar_inexistentes,
    menu_preprocesado,
)


@pytest.fixture
def datos():
    """12 pasos de 5 minutos con dos huecos: uno aislado y uno al final."""
    idx = pd.date_range("2025-01-01", periods=12, freq="5min")
    valores = [10.0, 20, np.nan, 40, 50, 60, 70, 80, 90, 100, 110, np.nan]
    return pd.DataFrame({COLUMNA: valores}, index=idx)


def respuestas(*textos):
    """Simula lo que escribe el usuario por consola."""
    iterador = iter(textos)
    return lambda _mensaje: next(iterador)


def test_contar_inexistentes(datos):
    assert contar_inexistentes(datos) == 2


def test_eliminar_filas(datos):
    resultado = aplicar_tratamiento(datos, "1")
    assert len(resultado) == 10
    assert contar_inexistentes(resultado) == 0


def test_rellenar_media_ventana(datos):
    resultado = aplicar_tratamiento(datos, "2", ventana="15min")
    assert resultado[COLUMNA].iloc[2] == pytest.approx(30.0)  # media de 20 y 40
    assert contar_inexistentes(resultado) == 0


def test_rellenar_mediana_ventana(datos):
    resultado = aplicar_tratamiento(datos, "3", ventana="15min")
    assert resultado[COLUMNA].iloc[11] == pytest.approx(110.0)
    assert contar_inexistentes(resultado) == 0


def test_rellenar_constante(datos):
    resultado = aplicar_tratamiento(datos, "4", valor=0.0)
    assert resultado[COLUMNA].iloc[2] == 0.0
    assert contar_inexistentes(resultado) == 0


def test_no_modifica_el_original(datos):
    aplicar_tratamiento(datos, "4", valor=0.0)
    assert contar_inexistentes(datos) == 2


def test_ventana_demasiado_pequena_da_error():
    idx = pd.date_range("2025-01-01", periods=10, freq="5min")
    df = pd.DataFrame({COLUMNA: [1.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 8, 9, 10]}, index=idx)
    with pytest.raises(ErrorPreprocesado, match="demasiado pequeña"):
        aplicar_tratamiento(df, "2", ventana="5min")


def test_ventana_no_valida_da_error(datos):
    with pytest.raises(ErrorPreprocesado, match="no válida"):
        aplicar_tratamiento(datos, "2", ventana="patata")


def test_menu_aplica_tras_confirmar(datos, capsys):
    resultado = menu_preprocesado(datos, respuestas("1", "s"))
    assert contar_inexistentes(resultado) == 0
    assert "completado con éxito" in capsys.readouterr().out


def test_menu_sin_confirmar_no_aplica_y_permite_cancelar(datos):
    assert menu_preprocesado(datos, respuestas("1", "n", "0")) is None


def test_menu_tras_error_permite_reintentar(datos, capsys):
    # Primero un valor constante no numérico (error), después una opción válida.
    resultado = menu_preprocesado(datos, respuestas("4", "abc", "4", "5", "s"))
    assert resultado[COLUMNA].iloc[2] == 5.0
    assert "no es un número válido" in capsys.readouterr().out


def test_menu_opcion_invalida(datos, capsys):
    menu_preprocesado(datos, respuestas("9", "0"))
    assert "no es una opción válida" in capsys.readouterr().out