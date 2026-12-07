"""Separación del dataset en entrenamiento y test mediante ventanas temporales.

HU #2, tarea #20. Cumple los criterios de aceptación de "Separación de datos":
- Divide en dos conjuntos disjuntos usando ventanas temporales ordenadas (nunca al azar).
- El usuario introduce por consola el tamaño de las ventanas.
- Solo se puede hacer con los datos ya preprocesados (sin valores inexistentes).
- Si no hay datos suficientes, muestra un error explicativo y cancela.
- Al terminar, muestra el tamaño de cada conjunto y un mensaje de confirmación.

El test es siempre la ventana más reciente. El entrenamiento es la ventana
inmediatamente anterior (o todos los datos anteriores si no se indica tamaño).
"""

import re
from collections.abc import Callable

import pandas as pd

from src.preprocesado import COLUMNA, contar_inexistentes

UNIDADES = {
    "hora": "hours", "horas": "hours", "h": "hours",
    "dia": "days", "dias": "days", "día": "days", "días": "days", "d": "days",
    "semana": "weeks", "semanas": "weeks", "s": "weeks",
    "mes": "months", "meses": "months", "m": "months",
    "año": "years", "años": "years", "anio": "years", "anios": "years", "a": "years",
}


class ErrorSeparacion(Exception):
    """Error al separar los datos, con un mensaje pensado para el usuario."""


def parsear_ventana(texto: str) -> pd.DateOffset:
    """Convierte textos como "1 mes", "12 meses", "2 semanas" o "7d" en un DateOffset."""
    texto = texto.strip().lower()
    coincidencia = re.fullmatch(r"(\d+)\s*([a-zñáí]+)", texto)
    if not coincidencia or coincidencia.group(2) not in UNIDADES:
        raise ErrorSeparacion(
            f"Ventana no válida: '{texto}'. Usa un número y una unidad, por ejemplo "
            "'1 mes', '12 meses', '2 semanas', '7 dias' o '24 horas'."
        )
    numero, unidad = int(coincidencia.group(1)), coincidencia.group(2)
    if numero <= 0:
        raise ErrorSeparacion("El tamaño de la ventana debe ser mayor que 0.")
    return pd.DateOffset(**{UNIDADES[unidad]: numero})


def separar_train_test(df: pd.DataFrame, ventana_test: pd.DateOffset,
                       ventana_train: pd.DateOffset | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa el dataset en dos ventanas temporales consecutivas y disjuntas.

    Args:
        df: datos preprocesados con índice temporal ordenado.
        ventana_test: tamaño de la ventana de test (la más reciente).
        ventana_train: tamaño de la ventana de entrenamiento, justo antes del
            test. Si es None, se usan todos los datos anteriores al test.

    Returns:
        (train, test)

    Raises:
        ErrorSeparacion: si los datos no están preprocesados o no hay suficientes.
    """
    if df.empty:
        raise ErrorSeparacion("No hay datos cargados.")
    if contar_inexistentes(df):
        raise ErrorSeparacion(
            "Los datos tienen valores inexistentes. Termina el preprocesado antes de separarlos."
        )

    df = df.sort_index()
    paso = df.index.to_series().diff().mode().iloc[0] if len(df) > 1 else pd.Timedelta(0)
    fin = df.index.max() + paso  # límite superior exclusivo
    inicio_test = fin - ventana_test
    inicio_train = inicio_test - ventana_train if ventana_train is not None else df.index.min()

    if inicio_train < df.index.min():
        raise ErrorSeparacion(
            f"No hay datos suficientes: las ventanas pedidas empiezan el {inicio_train:%d/%m/%Y %H:%M}, "
            f"pero los datos empiezan el {df.index.min():%d/%m/%Y %H:%M}. Reduce el tamaño de las ventanas."
        )

    test = df[df.index >= inicio_test]
    train = df[(df.index >= inicio_train) & (df.index < inicio_test)]
    if train.empty or test.empty:
        raise ErrorSeparacion("No hay datos suficientes: uno de los dos conjuntos quedaría vacío.")
    return train, test


def menu_separacion(df: pd.DataFrame, entrada: Callable[[str], str] = input
                    ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Pide por consola el tamaño de las ventanas y separa los datos.

    Returns:
        (train, test), o None si hay un error (el proceso se cancela).
    """
    print(f"\nDatos disponibles: {len(df)} filas, desde {df.index.min()} hasta {df.index.max()}.")
    try:
        ventana_test = parsear_ventana(entrada("Tamaño de la ventana de test (p. ej. '1 mes'): "))
        texto_train = entrada("Tamaño de la ventana de entrenamiento (Enter = todos los datos anteriores): ")
        ventana_train = parsear_ventana(texto_train) if texto_train.strip() else None
        train, test = separar_train_test(df, ventana_test, ventana_train)
    except ErrorSeparacion as error:
        print(f"Error: {error}\nSeparación cancelada.")
        return None

    print(f"\nEntrenamiento: {len(train)} filas ({train.index.min()} -> {train.index.max()})")
    print(f"Test:          {len(test)} filas ({test.index.min()} -> {test.index.max()})")
    print("Separación realizada correctamente.")
    return train, test


if __name__ == "__main__":
    from src.carga_datos import ErrorImportacion, detectar_inexistentes, importar_csv, previsualizar
    from src.preprocesado import menu_preprocesado

    ruta = input("Ruta del archivo CSV: ").strip().strip('"')
    try:
        datos = importar_csv(ruta)
        previsualizar(datos)
        datos, _ = detectar_inexistentes(datos)
        datos = menu_preprocesado(datos)
        if datos is not None:
            menu_separacion(datos)
    except ErrorImportacion as error:
        print(f"\nError: {error}")