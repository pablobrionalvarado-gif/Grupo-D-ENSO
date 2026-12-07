"""Importación de datos de demanda eléctrica desde archivos CSV.

Cumple los criterios de aceptación de la HU #2 (Entrada de archivos):
- Solo acepta archivos .csv
- Detecta automáticamente el separador de columnas y el indicador de texto
- Lee y usa el encabezado
- Convierte fechas y números correctamente
- Muestra mensajes de error claros si el archivo es inválido o está corrupto
- Lee solo las columnas necesarias (eficiente en memoria con archivos grandes)
- Permite previsualizar las primeras filas

Los valores inexistentes (NaN) NO se tratan aquí: eso lo hace el módulo de
preprocesado, donde el usuario elige qué hacer con ellos.
"""

import csv
import os

import pandas as pd

TAMANO_MUESTRA = 64 * 1024  # bytes que se leen para detectar el formato
CODIFICACIONES = ("utf-8-sig", "latin-1")
PALABRAS_FECHA = ("fecha", "date", "datetime", "time", "hora")
PALABRAS_DEMANDA_REAL = ("real",)


class ErrorImportacion(Exception):
    """Error al importar un CSV, con un mensaje pensado para el usuario."""


def _detectar_formato(ruta: str) -> tuple[str, str, str]:
    """Devuelve (separador, indicador_de_texto, codificación) del CSV."""
    for codificacion in CODIFICACIONES:
        try:
            with open(ruta, "r", encoding=codificacion, newline="") as f:
                muestra = f.read(TAMANO_MUESTRA)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ErrorImportacion("Archivo corrupto: no se puede leer el texto del archivo.")

    if not muestra.strip():
        raise ErrorImportacion("Formato de archivo inválido: el archivo está vacío.")

    try:
        dialecto = csv.Sniffer().sniff(muestra, delimiters=",;\t|")
    except csv.Error as e:
        raise ErrorImportacion(
            "Formato de archivo inválido: no se ha podido identificar el separador de columnas."
        ) from e

    return dialecto.delimiter, dialecto.quotechar or '"', codificacion


def _buscar_columna(columnas: list[str], palabras: tuple[str, ...]) -> str | None:
    """Devuelve la primera columna cuyo nombre contiene alguna de las palabras."""
    for col in columnas:
        if any(p in col.lower() for p in palabras):
            return col
    return None


def _convertir_fechas(columna: pd.Series) -> pd.Series:
    """Convierte texto a fecha probando formato ISO (2024-01-31) y europeo (31/01/2024)."""
    columna = columna.str.strip()
    iso = pd.to_datetime(columna, errors="coerce", format="ISO8601")
    if iso.notna().all():
        return iso
    europeo = pd.to_datetime(columna, errors="coerce", dayfirst=True)
    return iso if iso.notna().sum() >= europeo.notna().sum() else europeo


def importar_csv(ruta: str, col_fecha: str | None = None, col_demanda: str | None = None) -> pd.DataFrame:
    """Importa un CSV y devuelve un DataFrame con la demanda real indexada por fecha.

    Args:
        ruta: ruta al archivo .csv.
        col_fecha: nombre de la columna de fecha. Si es None, se detecta sola.
        col_demanda: nombre de la columna de demanda real. Si es None, se detecta sola.

    Returns:
        DataFrame con índice temporal ordenado y una única columna: la demanda real.
        Puede contener valores inexistentes (NaN), que se tratan en el preprocesado.

    Raises:
        ErrorImportacion: con un mensaje claro si algo falla.
    """
    # 1. El archivo existe y es .csv
    if not os.path.isfile(ruta):
        raise ErrorImportacion(f"El archivo no existe: {ruta}")
    if not ruta.lower().endswith(".csv"):
        raise ErrorImportacion("Formato de archivo inválido: el archivo debe tener extensión .csv")

    # 2. Separador, indicador de texto y codificación
    sep, comillas, codificacion = _detectar_formato(ruta)
    opciones = {"sep": sep, "quotechar": comillas, "encoding": codificacion}

    # 3. Leer solo el encabezado para elegir columnas
    try:
        encabezado = pd.read_csv(ruta, nrows=0, **opciones).columns.str.strip().tolist()
    except Exception as e:
        raise ErrorImportacion("Archivo corrupto: no se puede leer el encabezado.") from e

    if len(encabezado) < 2:
        raise ErrorImportacion(
            "Formato de archivo inválido: se necesitan al menos una columna de fecha y otra de demanda."
        )

    col_fecha = col_fecha or _buscar_columna(encabezado, PALABRAS_FECHA) or encabezado[0]
    col_demanda = col_demanda or _buscar_columna(encabezado, PALABRAS_DEMANDA_REAL)
    if col_demanda is None:
        raise ErrorImportacion(
            f"No se encuentra la columna de demanda real. Columnas disponibles: {encabezado}"
        )
    for col in (col_fecha, col_demanda):
        if col not in encabezado:
            raise ErrorImportacion(f"La columna '{col}' no existe. Columnas disponibles: {encabezado}")

    # 4. Leer solo las dos columnas necesarias (ahorra memoria)
    try:
        df = pd.read_csv(
            ruta,
            usecols=lambda c: c.strip() in (col_fecha, col_demanda),
            dtype=str,
            **opciones,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
        raise ErrorImportacion(f"Archivo corrupto: {e}") from e

    df.columns = df.columns.str.strip()
    if df.empty:
        raise ErrorImportacion("Formato de archivo inválido: el archivo no tiene filas de datos.")

    # 5. Convertir tipos: fecha y número
    fechas = _convertir_fechas(df[col_fecha])
    if fechas.isna().all():
        raise ErrorImportacion(f"La columna '{col_fecha}' no contiene fechas válidas.")
    n_fechas_malas = int(fechas.isna().sum())
    if n_fechas_malas:
        print(f"Aviso: se descartan {n_fechas_malas} filas con fecha no válida.")

    valores = df[col_demanda].str.strip()
    if sep != ",":  # en CSV con ';' es habitual la coma decimal
        valores = valores.str.replace(",", ".", regex=False)
    demanda = pd.to_numeric(valores, errors="coerce")

    resultado = (
        pd.DataFrame({"demanda_real": demanda.to_numpy()}, index=pd.DatetimeIndex(fechas, name="fecha"))
        .loc[lambda d: d.index.notna()]
        .sort_index()
    )
    resultado = resultado[~resultado.index.duplicated(keep="first")]
    return resultado


def detectar_inexistentes(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Detecta los valores inexistentes de la demanda real y avisa al usuario.

    Se consideran inexistentes:
    - Celdas vacías o NaN en la columna de demanda.
    - Pasos temporales que faltan en la serie (por ejemplo, si los datos van
      cada 5 minutos y falta la fila de las 10:15). Esos huecos se añaden
      como filas con NaN para que el preprocesado pueda tratarlos.

    Returns:
        (df con todos los pasos temporales, número total de valores inexistentes)
    """
    paso = df.index.to_series().diff().mode().iloc[0]  # paso temporal más habitual
    completo = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq=paso, name=df.index.name))

    n_vacios = int(df["demanda_real"].isna().sum())
    n_pasos_faltantes = len(completo) - len(df)
    total = int(completo["demanda_real"].isna().sum())

    print(f"\nPaso temporal detectado: {paso}")
    if total == 0:
        print("No se han encontrado valores inexistentes.")
    else:
        print(f"ATENCIÓN: hay {total} valores inexistentes en la demanda real "
              f"({total / len(completo):.2%} del total).")
        print(f"  - Celdas vacías o NaN: {n_vacios}")
        print(f"  - Pasos temporales que faltan: {n_pasos_faltantes}")

    return completo, total


def previsualizar(df: pd.DataFrame, n: int = 5) -> None:
    """Muestra las primeras filas y un pequeño resumen de los datos importados."""
    print(f"\nPrimeras {n} filas:")
    print(df.head(n).to_string())
    print(f"\nFilas: {len(df)} | Desde: {df.index.min()} | Hasta: {df.index.max()}")


if __name__ == "__main__":
    ruta = input("Ruta del archivo CSV: ").strip().strip('"')
    try:
        datos = importar_csv(ruta)
        previsualizar(datos)
        print("\nImportación completada correctamente.")
        datos, n_inexistentes = detectar_inexistentes(datos)
    except ErrorImportacion as error:
        print(f"\nError: {error}")
