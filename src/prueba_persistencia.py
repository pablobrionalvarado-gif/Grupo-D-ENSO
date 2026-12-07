"""Prueba de concepto: guardar y cargar un modelo predictivo de series temporales.

HU #3, tarea #33. Compara joblib y pickle.
"""
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

RUTA_SALIDA = Path("models")


def crear_serie_sintetica(n: int = 500):
    """Serie temporal sintética: tendencia + estacionalidad + ruido."""
    t = np.arange(n)
    y = 0.05 * t + 10 * np.sin(2 * np.pi * t / 24) + np.random.normal(0, 1, n)
    return t.reshape(-1, 1), y


def entrenar_modelo(X, y):
    modelo = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo.fit(X, y)
    return modelo


def probar_joblib(modelo, X):
    ruta = RUTA_SALIDA / "prueba.joblib"
    pred_antes = modelo.predict(X[:10])

    inicio = time.perf_counter()
    joblib.dump(modelo, ruta)
    t_guardar = time.perf_counter() - inicio

    inicio = time.perf_counter()
    cargado = joblib.load(ruta)
    t_cargar = time.perf_counter() - inicio

    assert np.allclose(pred_antes, cargado.predict(X[:10]))
    return ruta.stat().st_size, t_guardar, t_cargar


def probar_pickle(modelo, X):
    ruta = RUTA_SALIDA / "prueba.pkl"
    pred_antes = modelo.predict(X[:10])

    inicio = time.perf_counter()
    with open(ruta, "wb") as f:
        pickle.dump(modelo, f)
    t_guardar = time.perf_counter() - inicio

    inicio = time.perf_counter()
    with open(ruta, "rb") as f:
        cargado = pickle.load(f)
    t_cargar = time.perf_counter() - inicio

    assert np.allclose(pred_antes, cargado.predict(X[:10]))
    return ruta.stat().st_size, t_guardar, t_cargar


def main():
    RUTA_SALIDA.mkdir(exist_ok=True)
    X, y = crear_serie_sintetica()
    modelo = entrenar_modelo(X, y)

    for nombre, funcion in (("joblib", probar_joblib), ("pickle", probar_pickle)):
        tamanio, t_guardar, t_cargar = funcion(modelo, X)
        print(f"[{nombre}] OK | {tamanio / 1024:.1f} KB | "
              f"guardar {t_guardar:.4f}s | cargar {t_cargar:.4f}s")

    print("El modelo cargado da las mismas predicciones que el original.")


if __name__ == "__main__":
    main()