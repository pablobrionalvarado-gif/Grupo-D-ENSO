"""Persistencia de modelos entrenados junto con sus metadatos (HU #3 - Tarea #34)."""

import os
from typing import Any

import joblib


def guardar_modelo(
    modelo: Any,
    ruta_archivo: str,
    nombre_metodo: str,
    hiperparametros: dict[str, Any],
    paso_temporal: str,
    variable: str,
    metricas: dict[str, float],
) -> str:
    """Guarda un modelo entrenado con joblib junto con su información asociada."""
    if modelo is None:
        raise ValueError("El modelo a guardar no puede ser None.")
    if not ruta_archivo.lower().endswith(".joblib"):
        ruta_archivo = f"{ruta_archivo}.joblib"

    os.makedirs(os.path.dirname(ruta_archivo) or ".", exist_ok=True)

    paquete = {
        "modelo": modelo,
        "descripcion": {
            "paso_temporal": paso_temporal,
            "variable": variable,
        },
        "metodo": {
            "nombre": nombre_metodo,
            "hiperparametros": hiperparametros,
        },
        "metricas": metricas,
    }

    joblib.dump(paquete, ruta_archivo)
    return ruta_archivo


if __name__ == "__main__":
    from src.carga_datos import importar_csv
    from src.info_modelo import mostrar_info_modelo
    from src.metricas import calcular_metricas
    from src.modelo_regresion import (
        dividir_train_test_temporal,
        entrenar_modelo_regresion,
        generar_caracteristicas_temporales,
        predecir_regresion,
    )

    df_raw = importar_csv("data/Dataset_Prevision_Demanda.csv")
    df_feat = generar_caracteristicas_temporales(df_raw)
    X_train, X_test, y_train, y_test = dividir_train_test_temporal(df_feat)

    modelo = entrenar_modelo_regresion(X_train, y_train, tipo="random_forest")
    y_pred = predecir_regresion(modelo, X_test)

    metricas = calcular_metricas(y_test.values, y_pred)

    ruta_guardada = guardar_modelo(
        modelo=modelo,
        ruta_archivo="models/random_forest_demanda.joblib",
        nombre_metodo="RandomForestRegressor",
        hiperparametros={"n_estimators": 100, "random_state": 42},
        paso_temporal="1h",
        variable="demanda_real",
        metricas=metricas,
    )
    print(f"Modelo guardado correctamente en: {ruta_guardada}\n")

    paquete_cargado = joblib.load(ruta_guardada)
    mostrar_info_modelo(paquete_cargado)