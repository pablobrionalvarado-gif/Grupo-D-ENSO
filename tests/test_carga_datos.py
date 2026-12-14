"""Tests de la importación de CSV (HU #2, tarea #38.2 del plan de pruebas).

Cubren escenarios positivos (archivos correctos en distintos formatos) y
negativos (archivos inexistentes, vacíos, con formato no válido...).
"""

import os

import pandas as pd
import pytest

from src.carga_datos import (
    ErrorImportacion,
    detectar_inexistentes,
    importar_csv,
    previsualizar,
)

DATASET_OFICIAL = "data/Dataset_Prevision_Demanda.csv"


def crear_csv(tmp_path, contenido: str, nombre: str = "datos.csv") -> str:
    """Escribe un CSV temporal y devuelve su ruta."""
    ruta = tmp_path / nombre
    ruta.write_text(contenido, encoding="utf-8")
    return str(ruta)


# ---------------------------------------------------------------- Positivos


def test_importa_csv_con_comas(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01 00:00,100\n2025-01-01 00:05,110\n")
    df = importar_csv(ruta)
    assert list(df.columns) == ["demanda_real"]
    assert len(df) == 2
    assert df["demanda_real"].tolist() == [100, 110]


def test_detecta_punto_y_coma_y_coma_decimal(tmp_path):
    ruta = crear_csv(tmp_path, "fecha;demanda_real\n2025-01-01 00:00;100,5\n2025-01-01 00:05;110,25\n")
    df = importar_csv(ruta)
    assert df["demanda_real"].tolist() == [100.5, 110.25]


def test_convierte_fechas_formato_europeo(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n31/01/2025 10:00,100\n01/02/2025 10:00,110\n")
    df = importar_csv(ruta)
    assert df.index[0] == pd.Timestamp("2025-01-31 10:00")
    assert df.index[1] == pd.Timestamp("2025-02-01 10:00")


def test_indice_es_temporal_y_ordenado(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01 00:10,3\n2025-01-01 00:00,1\n2025-01-01 00:05,2\n")
    df = importar_csv(ruta)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert df["demanda_real"].tolist() == [1, 2, 3]


def test_elimina_fechas_duplicadas(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01 00:00,1\n2025-01-01 00:00,99\n")
    df = importar_csv(ruta)
    assert len(df) == 1
    assert df["demanda_real"].iloc[0] == 1


def test_solo_lee_la_demanda_real(tmp_path):
    ruta = crear_csv(
        tmp_path,
        "fecha,demanda_real,demanda_programada\n2025-01-01 00:00,100,105\n",
    )
    df = importar_csv(ruta)
    assert list(df.columns) == ["demanda_real"]


def test_columnas_indicadas_por_el_usuario(tmp_path):
    ruta = crear_csv(tmp_path, "momento,consumo\n2025-01-01 00:00,100\n")
    df = importar_csv(ruta, col_fecha="momento", col_demanda="consumo")
    assert df["demanda_real"].iloc[0] == 100


def test_celda_vacia_se_conserva_como_nan(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01 00:00,100\n2025-01-01 00:05,\n")
    df = importar_csv(ruta)
    assert df["demanda_real"].isna().sum() == 1


def test_previsualizar_muestra_primeras_filas(tmp_path, capsys):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01 00:00,100\n2025-01-01 00:05,110\n")
    previsualizar(importar_csv(ruta), n=1)
    salida = capsys.readouterr().out
    assert "Primeras 1 filas" in salida
    assert "Filas: 2" in salida


# ---------------------------------------------------------------- Negativos


def test_error_si_archivo_no_existe():
    with pytest.raises(ErrorImportacion, match="no existe"):
        importar_csv("no_existe.csv")


def test_error_si_no_es_csv(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01,1\n", nombre="datos.txt")
    with pytest.raises(ErrorImportacion, match="Formato de archivo inválido"):
        importar_csv(ruta)


def test_error_si_archivo_vacio(tmp_path):
    ruta = crear_csv(tmp_path, "")
    with pytest.raises(ErrorImportacion, match="vacío"):
        importar_csv(ruta)


def test_error_si_solo_hay_encabezado(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n")
    with pytest.raises(ErrorImportacion):
        importar_csv(ruta)


def test_error_si_falta_columna_demanda_real(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,temperatura\n2025-01-01 00:00,10\n")
    with pytest.raises(ErrorImportacion, match="demanda real"):
        importar_csv(ruta)


def test_error_si_columna_indicada_no_existe(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01 00:00,10\n")
    with pytest.raises(ErrorImportacion, match="no existe"):
        importar_csv(ruta, col_demanda="inventada")


def test_error_si_fechas_no_validas(tmp_path):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\nayer,10\nhoy,20\n")
    with pytest.raises(ErrorImportacion, match="fechas válidas"):
        importar_csv(ruta)


def test_error_si_solo_hay_una_columna(tmp_path):
    ruta = crear_csv(tmp_path, "demanda_real\n10\n20\n")
    with pytest.raises(ErrorImportacion):
        importar_csv(ruta)


# ------------------------------------------------- Detección de inexistentes


def test_sin_valores_inexistentes(tmp_path, capsys):
    ruta = crear_csv(tmp_path, "fecha,demanda_real\n2025-01-01 00:00,1\n2025-01-01 00:05,2\n2025-01-01 00:10,3\n")
    completo, total = detectar_inexistentes(importar_csv(ruta))
    assert total == 0
    assert len(completo) == 3
    assert "No se han encontrado" in capsys.readouterr().out


def test_detecta_celdas_vacias_y_pasos_que_faltan(tmp_path, capsys):
    # Paso de 5 min: falta la fila de las 00:10 y la de las 00:15 está vacía
    ruta = crear_csv(
        tmp_path,
        "fecha,demanda_real\n2025-01-01 00:00,1\n2025-01-01 00:05,2\n"
        "2025-01-01 00:15,\n2025-01-01 00:20,5\n2025-01-01 00:25,6\n",
    )
    completo, total = detectar_inexistentes(importar_csv(ruta))
    assert total == 2
    assert len(completo) == 6  # se añade el paso que faltaba
    salida = capsys.readouterr().out
    assert "Celdas vacías o NaN: 1" in salida
    assert "Pasos temporales que faltan: 1" in salida


# ------------------------------------------------------- Dataset del campus


@pytest.mark.skipif(not os.path.exists(DATASET_OFICIAL), reason="Dataset oficial no disponible")
def test_dataset_oficial_del_campus():
    df = importar_csv(DATASET_OFICIAL)
    assert len(df) == 114048
    completo, total = detectar_inexistentes(df)
    assert total == 0
    assert (completo.index[1] - completo.index[0]) == pd.Timedelta(minutes=5)