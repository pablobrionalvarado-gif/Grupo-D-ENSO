"""Preprocesado de datos: tratamiento de valores inexistentes desde un menú de consola.

HU #2, tarea #19. Cumple los criterios de aceptación de "Preprocesado de datos":
- Avisa de cuántos valores inexistentes hay (la detección la hace carga_datos).
- Permite eliminar filas o rellenar con la media, la mediana de una ventana
  temporal o un valor constante introducido por el usuario.
- Pide confirmación antes de aplicar los cambios y muestra un mensaje de éxito.
- Si algo falla, muestra un error claro y deja cambiar las opciones y reintentar.
"""

from collections.abc import Callable

import pandas as pd

COLUMNA = "demanda_real"
VENTANA_POR_DEFECTO = "1h"

OPCIONES = {
    "1": "Eliminar las filas con valores inexistentes",
    "2": "Rellenar con la media de una ventana temporal",
    "3": "Rellenar con la mediana de una ventana temporal",
    "4": "Rellenar con un valor constante",
    "0": "Cancelar sin hacer cambios",
}


class ErrorPreprocesado(Exception):
    """Error durante el preprocesado, con un mensaje pensado para el usuario."""


# ---------------------------------------------------------------------------
# Tratamientos (funciones puras: no leen ni escriben en consola)
# ---------------------------------------------------------------------------
def contar_inexistentes(df: pd.DataFrame) -> int:
    return int(df[COLUMNA].isna().sum())


def eliminar_filas(df: pd.DataFrame) -> pd.DataFrame:
    resultado = df.dropna(subset=[COLUMNA])
    if resultado.empty:
        raise ErrorPreprocesado("Al eliminar las filas con valores inexistentes no queda ningún dato.")
    return resultado


def rellenar_ventana(df: pd.DataFrame, estadistico: str, ventana: str) -> pd.DataFrame:
    """Rellena cada hueco con la media o la mediana de los valores de su alrededor.

    Args:
        estadistico: "media" o "mediana".
        ventana: ancho de la ventana temporal centrada en el hueco, en formato
            de pandas (por ejemplo "30min", "1h", "1D").
    """
    if estadistico not in ("media", "mediana"):
        raise ErrorPreprocesado(f"Estadístico no válido: {estadistico}")
    try:
        movil = df[COLUMNA].rolling(ventana, center=True, min_periods=1)
    except ValueError as e:
        raise ErrorPreprocesado(
            f"Ventana temporal no válida: '{ventana}'. Usa por ejemplo 30min, 1h o 1D."
        ) from e
    valores = movil.mean() if estadistico == "media" else movil.median()

    resultado = df.copy()
    resultado[COLUMNA] = resultado[COLUMNA].fillna(valores)

    restantes = contar_inexistentes(resultado)
    if restantes:
        raise ErrorPreprocesado(
            f"La ventana '{ventana}' es demasiado pequeña: quedan {restantes} valores sin rellenar "
            "porque hay huecos más largos que la ventana. Prueba con una ventana mayor."
        )
    return resultado


def rellenar_constante(df: pd.DataFrame, valor: float) -> pd.DataFrame:
    resultado = df.copy()
    resultado[COLUMNA] = resultado[COLUMNA].fillna(valor)
    return resultado


def aplicar_tratamiento(df: pd.DataFrame, opcion: str, ventana: str = VENTANA_POR_DEFECTO,
                        valor: float | None = None) -> pd.DataFrame:
    """Aplica la opción elegida en el menú y devuelve un DataFrame nuevo."""
    if opcion == "1":
        return eliminar_filas(df)
    if opcion == "2":
        return rellenar_ventana(df, "media", ventana)
    if opcion == "3":
        return rellenar_ventana(df, "mediana", ventana)
    if opcion == "4":
        if valor is None:
            raise ErrorPreprocesado("Falta el valor constante para rellenar.")
        return rellenar_constante(df, valor)
    raise ErrorPreprocesado(f"Opción no válida: {opcion}")


# ---------------------------------------------------------------------------
# Menú de consola
# ---------------------------------------------------------------------------
def _pedir_parametros(opcion: str, entrada: Callable[[str], str]) -> dict:
    """Pide por consola los datos extra que necesita cada opción."""
    if opcion in ("2", "3"):
        ventana = entrada(f"Ancho de la ventana temporal (Enter = {VENTANA_POR_DEFECTO}): ").strip()
        return {"ventana": ventana or VENTANA_POR_DEFECTO}
    if opcion == "4":
        texto = entrada("Valor constante: ").strip().replace(",", ".")
        try:
            return {"valor": float(texto)}
        except ValueError as e:
            raise ErrorPreprocesado(f"'{texto}' no es un número válido.") from e
    return {}


def menu_preprocesado(df: pd.DataFrame, entrada: Callable[[str], str] = input) -> pd.DataFrame | None:
    """Muestra el menú hasta que el usuario aplica un tratamiento o cancela.

    Args:
        df: datos con índice temporal y la columna de demanda real (puede tener NaN).
        entrada: función para leer de consola. Se puede sustituir en los tests.

    Returns:
        El DataFrame preprocesado, o None si el usuario cancela.
    """
    n = contar_inexistentes(df)
    if n == 0:
        print("\nNo hay valores inexistentes: no es necesario preprocesar.")
        return df

    print(f"\nATENCIÓN: hay {n} valores inexistentes ({n / len(df):.2%} de las filas).")
    while True:
        print("\n¿Qué quieres hacer con los valores inexistentes?")
        for clave, texto in OPCIONES.items():
            print(f"  {clave}. {texto}")
        opcion = entrada("Opción: ").strip()

        if opcion == "0":
            print("Preprocesado cancelado. No se han aplicado cambios.")
            return None
        if opcion not in OPCIONES:
            print(f"Error: '{opcion}' no es una opción válida.")
            continue

        try:
            parametros = _pedir_parametros(opcion, entrada)
            confirmar = entrada(f"Se va a aplicar: {OPCIONES[opcion]}. ¿Confirmar? (s/n): ")
            if confirmar.strip().lower() not in ("s", "si", "sí"):
                print("Cambios no aplicados. Puedes elegir otra opción.")
                continue
            resultado = aplicar_tratamiento(df, opcion, **parametros)
        except ErrorPreprocesado as error:
            print(f"Error: {error}\nModifica las opciones y vuelve a intentarlo.")
            continue

        print(f"\nPreprocesado completado con éxito. Filas resultantes: {len(resultado)} "
              f"(valores inexistentes restantes: {contar_inexistentes(resultado)}).")
        return resultado


if __name__ == "__main__":
    from src.carga_datos import ErrorImportacion, detectar_inexistentes, importar_csv, previsualizar

    ruta = input("Ruta del archivo CSV: ").strip().strip('"')
    try:
        datos = importar_csv(ruta)
        previsualizar(datos)
        datos, _ = detectar_inexistentes(datos)
        menu_preprocesado(datos)
    except ErrorImportacion as error:
        print(f"\nError: {error}")