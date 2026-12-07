"""Carga de modelos predictivos guardados (HU #3).

FORMATO ACORDADO DEL "PAQUETE" DE MODELO
Cada modelo se guarda (con joblib o pickle) como un diccionario con estas claves:

    {
        "modelo": <objeto entrenado, con .predict()>,
        "nombre": "Regresión lineal",               # método predictivo
        "descripcion": "Previsión de demanda a corto plazo",
        "variable": "demanda_real",                 # variable observada
        "paso_temporal": "5 min",                   # paso temporal de los datos
        "hiperparametros": {"fit_intercept": True}, # valores de los hiperparámetros
        "metricas": {"MAE": 120.5, "RMSE": 160.2, "MAPE": 0.45},
    }

Para guardarlo (lo usa la tarea #34):
    import joblib
    joblib.dump(paquete, "models/regresion.joblib")
"""

import os
import pickle
from collections.abc import Callable

import joblib

CARPETA_MODELOS = "models"
EXTENSIONES = (".joblib", ".pkl")
CLAVES_OBLIGATORIAS = ("modelo", "nombre", "variable", "paso_temporal", "hiperparametros", "metricas")


class ErrorCargaModelo(Exception):
    """Error al cargar un modelo, con un mensaje pensado para el usuario."""


def listar_modelos(carpeta: str = CARPETA_MODELOS) -> list[str]:
    """Devuelve las rutas de los modelos guardados en la carpeta."""
    if not os.path.isdir(carpeta):
        return []
    return sorted(
        os.path.join(carpeta, f) for f in os.listdir(carpeta) if f.lower().endswith(EXTENSIONES)
    )


def elegir_archivo(carpeta: str = CARPETA_MODELOS, entrada: Callable[[str], str] = input) -> str:
    """Muestra un menú en consola para elegir un modelo guardado o escribir una ruta.

    Args:
        entrada: función para leer de consola. Se puede sustituir en los tests.
    """
    modelos = listar_modelos(carpeta)
    print("\n=== Cargar modelo ===")
    if modelos:
        for i, ruta in enumerate(modelos, start=1):
            print(f"  {i}. {os.path.basename(ruta)}")
        print("  0. Escribir otra ruta")
        opcion = entrada("Elige un modelo: ").strip()
        if opcion.isdigit() and 1 <= int(opcion) <= len(modelos):
            return modelos[int(opcion) - 1]
    else:
        print(f"No hay modelos guardados en '{carpeta}/'.")
    return entrada("Ruta del archivo del modelo (.joblib o .pkl): ").strip().strip('"')


def cargar_modelo(ruta: str) -> dict:
    """Carga un paquete de modelo desde un archivo .joblib o .pkl.

    Raises:
        ErrorCargaModelo: si el archivo no existe, no es válido o está corrupto.
    """
    if not os.path.isfile(ruta):
        raise ErrorCargaModelo(f"El archivo no existe: {ruta}")
    if not ruta.lower().endswith(EXTENSIONES):
        raise ErrorCargaModelo("Formato no válido: el archivo debe ser .joblib o .pkl")
    if os.path.getsize(ruta) == 0:
        raise ErrorCargaModelo("Archivo corrupto: el archivo está vacío.")

    try:
        if ruta.lower().endswith(".pkl"):
            with open(ruta, "rb") as f:
                paquete = pickle.load(f)
        else:
            paquete = joblib.load(ruta)
    except Exception as e:
        raise ErrorCargaModelo(f"Archivo corrupto o no es un modelo válido ({type(e).__name__}).") from e

    if not isinstance(paquete, dict):
        raise ErrorCargaModelo("El archivo no contiene un paquete de modelo con el formato acordado.")
    faltan = [c for c in CLAVES_OBLIGATORIAS if c not in paquete]
    if faltan:
        raise ErrorCargaModelo(f"Al paquete del modelo le faltan datos: {faltan}")
    if not hasattr(paquete["modelo"], "predict"):
        raise ErrorCargaModelo("El objeto guardado no es un modelo predictivo (no tiene .predict()).")

    return paquete


def menu_cargar_modelo(carpeta: str = CARPETA_MODELOS,
                       entrada: Callable[[str], str] = input) -> dict | None:
    """Pide un modelo hasta que se carga bien o el usuario decide no reintentar (tarea #36).

    Si el archivo no es válido o está corrupto, muestra el error y ofrece cargar
    otro. Nunca lanza excepciones, para no afectar al resto de la aplicación.

    Returns:
        El paquete del modelo cargado, o None si el usuario cancela.
    """
    while True:
        ruta = elegir_archivo(carpeta, entrada)
        try:
            paquete = cargar_modelo(ruta)
        except ErrorCargaModelo as error:
            print(f"\nError: {error}")
            reintentar = entrada("¿Quieres intentar cargar otro archivo? (s/n): ")
            if reintentar.strip().lower() in ("s", "si", "sí"):
                continue
            print("Carga de modelo cancelada.")
            return None

        print(f"\nModelo '{paquete['nombre']}' recuperado correctamente desde {ruta}.")
        return paquete


if __name__ == "__main__":
    menu_cargar_modelo()