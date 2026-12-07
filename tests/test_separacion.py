import numpy as np
import pandas as pd
import pytest

from src.preprocesado import COLUMNA
from src.separacion import ErrorSeparacion, menu_separacion, parsear_ventana, separar_train_test


@pytest.fixture
def trece_meses():
    """Datos horarios de enero 2025 a enero 2026 (13 meses), como el dataset del campus."""
    idx = pd.date_range("2025-01-01", "2026-01-31 23:00", freq="h")
    return pd.DataFrame({COLUMNA: np.arange(len(idx), dtype=float)}, index=idx)


def respuestas(*textos):
    iterador = iter(textos)
    return lambda _mensaje: next(iterador)


@pytest.mark.parametrize("texto, esperado", [
    ("1 mes", pd.DateOffset(months=1)),
    ("12 meses", pd.DateOffset(months=12)),
    ("2 semanas", pd.DateOffset(weeks=2)),
    ("7d", pd.DateOffset(days=7)),
    ("24 Horas", pd.DateOffset(hours=24)),
])
def test_parsear_ventana(texto, esperado):
    assert parsear_ventana(texto) == esperado


@pytest.mark.parametrize("texto", ["", "mes", "1.5 meses", "3 lustros", "0 meses"])
def test_parsear_ventana_invalida(texto):
    with pytest.raises(ErrorSeparacion):
        parsear_ventana(texto)


def test_test_es_el_ultimo_mes(trece_meses):
    train, test = separar_train_test(trece_meses, pd.DateOffset(months=1))
    assert test.index.min() == pd.Timestamp("2026-01-01 00:00")
    assert test.index.max() == pd.Timestamp("2026-01-31 23:00")
    assert train.index.max() < test.index.min()


def test_conjuntos_disjuntos_y_completos(trece_meses):
    train, test = separar_train_test(trece_meses, pd.DateOffset(months=1))
    assert train.index.intersection(test.index).empty
    assert len(train) + len(test) == len(trece_meses)


def test_ventana_anual_mas_mensual_con_13_meses(trece_meses):
    train, test = separar_train_test(trece_meses, pd.DateOffset(months=1), pd.DateOffset(years=1))
    assert train.index.min() == pd.Timestamp("2025-01-01 00:00")
    assert len(train) == 365 * 24


def test_datos_insuficientes_da_error(trece_meses):
    with pytest.raises(ErrorSeparacion, match="No hay datos suficientes"):
        separar_train_test(trece_meses, pd.DateOffset(months=2), pd.DateOffset(years=1))


def test_exige_preprocesado(trece_meses):
    trece_meses.iloc[5, 0] = np.nan
    with pytest.raises(ErrorSeparacion, match="preprocesado"):
        separar_train_test(trece_meses, pd.DateOffset(months=1))


def test_menu_muestra_tamanos_y_confirmacion(trece_meses, capsys):
    train, test = menu_separacion(trece_meses, respuestas("1 mes", ""))
    salida = capsys.readouterr().out
    assert f"{len(train)} filas" in salida and f"{len(test)} filas" in salida
    assert "Separación realizada correctamente" in salida


def test_menu_cancela_si_hay_error(trece_meses, capsys):
    assert menu_separacion(trece_meses, respuestas("2 meses", "1 año")) is None
    assert "Separación cancelada" in capsys.readouterr().out