"""Creación, evaluación y visualización de modelos predictivos (HU #4, tareas 4.6-4.9).

Funciones "puras" (sin ventanas) que la GUI llama desde sus botones:

    paquete = crear_modelo(train, "random_forest")          # 4.6 entrenar SOLO con train
    predicciones, metricas = evaluar_modelo(paquete, train, test)  # 4.7 métrica con test
    figura = grafica_prediccion(test, predicciones)         # 4.8 gráfica para la GUI
    secciones = secciones_info(paquete)                     # 4.9 textos de información

`train` y `test` son los DataFrames que devuelve separar_train_test()
(índice temporal y columna "demanda_real", ya preprocesados).

El "paquete" que se devuelve tiene el mismo formato que guardar_modelo(),
así que se puede guardar y cargar con las funciones que ya existen.
"""

import warnings

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from statsmodels.tsa.holtwinters import ExponentialSmoothing

try:  # funciona con "python -m src.creacion_modelo" y desde la GUI
    from src.metricas import calcular_metricas
    from src.modelo_regresion import entrenar_modelo_regresion, generar_caracteristicas_temporales
    from src.modelo_series_temporales import entrenar_arima
except ModuleNotFoundError as error:
    if error.name != "src":  # falta una librería: que se vea el error real
        raise
    from metricas import calcular_metricas
    from modelo_regresion import entrenar_modelo_regresion, generar_caracteristicas_temporales
    from modelo_series_temporales import entrenar_arima

COLUMNA_SALIDA = "demanda_real"

TIPOS_MODELO = {
    "ridge": "Regresión Ridge",
    "random_forest": "Random Forest",
    "holt_winters": "Suavizado exponencial (Holt-Winters)",
    "arima": "ARIMA",
}
TIPOS_REGRESION = ("ridge", "random_forest")

# Los modelos de series temporales son lentos con muchos datos: se entrenan
# solo con los últimos días del conjunto de entrenamiento.
DIAS_MAX_SERIES_TEMPORALES = 28


class ErrorCreacionModelo(Exception):
    """Error al crear o evaluar un modelo, con un mensaje pensado para el usuario."""


# ---------------------------------------------------------------- Auxiliares


class ModeloConPerfil:
    """ARIMA ajustado sobre la demanda menos su perfil típico (diario o semanal).

    Un ARIMA sin estacionalidad tiende a la media al predecir varios días; si se
    le quita antes el perfil típico (p. ej. "los lunes a las 9:00 la demanda es X")
    y se vuelve a sumar después, la predicción mejora muchísimo.
    """

    def __init__(self, ajustado, perfil: pd.Series, paso: pd.Timedelta, semanal: bool, siguiente: pd.Timestamp):
        self.ajustado = ajustado
        self.perfil = perfil
        self.paso = paso
        self.semanal = semanal
        self.siguiente = siguiente  # primer instante después del entrenamiento

    @staticmethod
    def clave(indice: pd.DatetimeIndex, paso: pd.Timedelta, semanal: bool) -> np.ndarray:
        minutos_paso = max(1, int(paso.total_seconds() // 60))
        clave = (indice.hour * 60 + indice.minute) // minutos_paso
        if semanal:
            clave = clave + indice.dayofweek * (1440 // minutos_paso)
        return np.asarray(clave)

    def forecast(self, steps: int) -> np.ndarray:
        indice = pd.date_range(self.siguiente, periods=steps, freq=self.paso)
        perfil = self.perfil.reindex(self.clave(indice, self.paso, self.semanal)).fillna(self.perfil.mean())
        return np.asarray(self.ajustado.forecast(steps), dtype=float) + perfil.to_numpy()

    def predict(self, steps: int) -> np.ndarray:
        return self.forecast(steps)


def columnas_entrada_disponibles() -> list[str]:
    """Columnas de entrada que puede elegir el usuario para los modelos de regresión (tarea 4.5)."""
    ejemplo = pd.DataFrame(
        {COLUMNA_SALIDA: np.arange(30.0)},
        index=pd.date_range("2025-01-01", periods=30, freq="h"),
    )
    return [c for c in generar_caracteristicas_temporales(ejemplo).columns if c != COLUMNA_SALIDA]


def _paso_temporal(df: pd.DataFrame) -> pd.Timedelta:
    return df.index.to_series().diff().mode().iloc[0]


def _texto_paso(paso: pd.Timedelta) -> str:
    minutos = int(paso.total_seconds() // 60)
    if minutos % 1440 == 0:
        return f"{minutos // 1440} día(s)"
    if minutos % 60 == 0:
        return f"{minutos // 60} hora(s)"
    return f"{minutos} min"


def _validar_datos(df: pd.DataFrame, nombre: str) -> None:
    """Comprueba que los datos son coherentes antes de usarlos."""
    if df is None or len(df) == 0:
        raise ErrorCreacionModelo(f"El conjunto de {nombre} está vacío. Carga y separa los datos primero.")
    if COLUMNA_SALIDA not in df.columns:
        raise ErrorCreacionModelo(f"El conjunto de {nombre} no tiene la columna '{COLUMNA_SALIDA}'.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ErrorCreacionModelo(f"El conjunto de {nombre} no tiene un índice temporal.")
    if df[COLUMNA_SALIDA].isna().any():
        raise ErrorCreacionModelo(
            f"Datos inconsistentes: el conjunto de {nombre} tiene valores inexistentes. "
            "Termina el preprocesado antes de crear el modelo."
        )


# ------------------------------------------------------------- 4.6 Crear


def crear_modelo(train: pd.DataFrame, tipo: str, columnas_entrada: list[str] | None = None) -> dict:
    """Crea y entrena un modelo usando ÚNICAMENTE el conjunto de entrenamiento.

    Args:
        train: conjunto de entrenamiento (de separar_train_test).
        tipo: una de las claves de TIPOS_MODELO.
        columnas_entrada: para los modelos de regresión, columnas de entrada
            elegidas por el usuario. None = todas las disponibles.

    Returns:
        Paquete del modelo con el formato de guardar_modelo(). Las métricas
        quedan vacías hasta llamar a evaluar_modelo().

    Raises:
        ErrorCreacionModelo: con un mensaje claro si algo falla.
    """
    if tipo not in TIPOS_MODELO:
        raise ErrorCreacionModelo(f"Tipo de modelo no válido: '{tipo}'. Opciones: {list(TIPOS_MODELO)}")
    _validar_datos(train, "entrenamiento")

    paso = _paso_temporal(train)
    pasos_por_dia = max(1, int(pd.Timedelta(days=1) / paso))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # avisos internos de statsmodels/sklearn que no aportan al usuario
            if tipo in TIPOS_REGRESION:
                disponibles = columnas_entrada_disponibles()
                columnas = list(columnas_entrada) if columnas_entrada else disponibles
                no_validas = [c for c in columnas if c not in disponibles]
                if no_validas:
                    raise ErrorCreacionModelo(f"Columnas de entrada no válidas: {no_validas}")

                datos = generar_caracteristicas_temporales(train)
                if len(datos) < 10:
                    raise ErrorCreacionModelo("No hay datos de entrenamiento suficientes para crear el modelo.")
                modelo = entrenar_modelo_regresion(datos[columnas], datos[COLUMNA_SALIDA], tipo=tipo)
                hiperparametros = {
                    k: v for k, v in modelo.get_params().items()
                    if k in ("alpha", "n_estimators", "max_depth", "min_samples_split", "random_state")
                }
            else:
                columnas = []
                serie = train[COLUMNA_SALIDA].astype(float).asfreq(paso)
                serie = serie.iloc[-DIAS_MAX_SERIES_TEMPORALES * pasos_por_dia:]
                if tipo == "holt_winters":
                    if len(serie) < 2 * pasos_por_dia:
                        raise ErrorCreacionModelo("Holt-Winters necesita al menos 2 días de entrenamiento.")
                    # Sin tendencia: con tendencia aditiva la predicción a varios días se dispara.
                    # Estacionalidad semanal si hay al menos 2 semanas (capta el efecto del fin
                    # de semana); si no, diaria.
                    periodo = 7 * pasos_por_dia if len(serie) >= 14 * pasos_por_dia else pasos_por_dia
                    modelo = ExponentialSmoothing(
                        serie, trend=None, seasonal="add", seasonal_periods=periodo
                    ).fit(optimized=True)
                    hiperparametros = {
                        "trend": None,
                        "seasonal": "add",
                        "estacionalidad": "semanal" if periodo > pasos_por_dia else "diaria",
                        "seasonal_periods": periodo,
                    }
                else:
                    semanal = len(serie) >= 7 * pasos_por_dia
                    claves = ModeloConPerfil.clave(serie.index, paso, semanal)
                    perfil = serie.groupby(claves).mean()
                    residuo = serie - perfil.reindex(claves).to_numpy()
                    ajustado = entrenar_arima(residuo, orden=(2, 0, 1))
                    modelo = ModeloConPerfil(ajustado, perfil, paso, semanal, serie.index.max() + paso)
                    hiperparametros = {
                        "order": (2, 0, 1),
                        "perfil_eliminado": "semanal" if semanal else "diario",
                    }
                hiperparametros["dias_entrenamiento"] = round(len(serie) / pasos_por_dia, 1)
    except ErrorCreacionModelo:
        raise
    except Exception as e:  # cualquier fallo de la librería se muestra claro al usuario
        raise ErrorCreacionModelo(f"No se ha podido crear el modelo: {e}") from e

    return {
        "modelo": modelo,
        "descripcion": {
            "paso_temporal": _texto_paso(paso),
            "variable": COLUMNA_SALIDA,
            "columnas_entrada": columnas,
            "tipo": tipo,
        },
        "metodo": {"nombre": TIPOS_MODELO[tipo], "hiperparametros": hiperparametros},
        "metricas": {},
    }


# ----------------------------------------------------------- 4.7 Evaluar


def evaluar_modelo(paquete: dict, train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Predice sobre el conjunto de test y calcula la métrica general del modelo.

    `train` solo se usa como contexto (los retardos del primer instante de test),
    nunca para ajustar el modelo.

    Returns:
        (predicciones con el mismo índice que test, métricas {"MAE", "RMSE", "MAPE"}).
        Las métricas también se guardan en paquete["metricas"].
    """
    _validar_datos(test, "test")
    tipo = paquete["descripcion"].get("tipo")
    modelo = paquete["modelo"]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if tipo in TIPOS_REGRESION:
                columnas = paquete["descripcion"]["columnas_entrada"]
                todo = pd.concat([train, test]) if train is not None else test
                datos = generar_caracteristicas_temporales(todo).loc[lambda d: d.index >= test.index.min()]
                valores = modelo.predict(datos[columnas])
                predicciones = pd.Series(valores, index=datos.index, name="prediccion")
            else:
                valores = np.asarray(modelo.forecast(steps=len(test)), dtype=float)
                predicciones = pd.Series(valores, index=test.index, name="prediccion")
            reales = test[COLUMNA_SALIDA].loc[predicciones.index]
            metricas = calcular_metricas(reales.values, predicciones.values)
    except Exception as e:
        raise ErrorCreacionModelo(f"No se ha podido evaluar el modelo: {e}") from e

    paquete["metricas"] = metricas
    return predicciones, metricas


# ----------------------------------------------------------- 4.8 Gráfica


def grafica_prediccion(test: pd.DataFrame, predicciones: pd.Series, titulo: str | None = None) -> Figure:
    """Figura con la curva predicha y los puntos observados en cada paso temporal.

    Devuelve una Figure de matplotlib (sin pyplot), lista para meterla en
    Tkinter con FigureCanvasTkAgg o guardarla con figura.savefig().
    """
    reales = test[COLUMNA_SALIDA].loc[predicciones.index]
    figura = Figure(figsize=(9, 4.5), tight_layout=True)
    ax = figura.add_subplot(111)
    ax.scatter(reales.index, reales.values, s=4, color="#9aa0a6", label="Demanda observada")
    ax.plot(predicciones.index, predicciones.values, color="#1a73e8", linewidth=1.4, label="Demanda predicha")
    ax.set_title(titulo or "Demanda eléctrica: predicción frente a observaciones")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Demanda (MW)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    figura.autofmt_xdate()
    return figura


# ------------------------------------------------------- 4.9 Información


def secciones_info(paquete: dict) -> dict[str, str]:
    """Textos de las tres ventanas de información que pide la HU #4.

    Returns:
        {"Descripción del modelo": ..., "Método predictivo": ..., "Métrica general": ...}
    """
    desc = paquete["descripcion"]
    metodo = paquete["metodo"]
    metricas = paquete.get("metricas") or {}

    descripcion = (
        f"Variable observada: {desc.get('variable', 'No disponible')}\n"
        f"Paso temporal: {desc.get('paso_temporal', 'No disponible')}"
    )
    if desc.get("columnas_entrada"):
        descripcion += "\nColumnas de entrada: " + ", ".join(desc["columnas_entrada"])

    hiper = metodo.get("hiperparametros") or {}
    lineas_hiper = [f"  - {k}: {v}" for k, v in hiper.items()] or ["  (ninguno)"]
    caracteristicas = f"Método: {metodo.get('nombre', 'No disponible')}\nHiperparámetros:\n" + "\n".join(lineas_hiper)

    if metricas:
        texto_metricas = "\n".join(
            f"{k}: {v:.2f}{' %' if k == 'MAPE' else ''}" for k, v in metricas.items()
        )
    else:
        texto_metricas = "El modelo todavía no se ha evaluado con el conjunto de test."

    return {
        "Descripción del modelo": descripcion,
        "Método predictivo": caracteristicas,
        "Métrica general": texto_metricas,
    }


if __name__ == "__main__":
    import time

    from src.carga_datos import importar_csv
    from src.separacion import parsear_ventana, separar_train_test

    datos = importar_csv("data/Dataset_Prevision_Demanda.csv")
    train, test = separar_train_test(datos, parsear_ventana("1 semana"), parsear_ventana("4 semanas"))
    print(f"Train: {len(train)} filas | Test: {len(test)} filas\n")

    for tipo in TIPOS_MODELO:
        inicio = time.time()
        paquete = crear_modelo(train, tipo)
        predicciones, metricas = evaluar_modelo(paquete, train, test)
        print(f"{TIPOS_MODELO[tipo]:40s} MAPE = {metricas['MAPE']:.2f} %  ({time.time() - inicio:.1f} s)")

    grafica_prediccion(test, predicciones).savefig("models/ejemplo_prediccion.png")
    print("\nGráfica de ejemplo guardada en models/ejemplo_prediccion.png")
    for titulo, texto in secciones_info(paquete).items():
        print(f"\n== {titulo} ==\n{texto}")