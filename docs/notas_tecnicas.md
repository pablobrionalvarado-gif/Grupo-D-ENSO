# Notas técnicas — Sistema de Previsión de Demanda Eléctrica (HU #7 - Tarea #74)

## 1. Arquitectura general
Aplicación de escritorio en **Python / Tkinter** (`ttk` + `matplotlib`) organizada en torno a un flujo modular en `src/`:

- **Ingesta y preparación:** `carga_datos.py`, `preprocesado.py`, `separacion.py`.
- **Modelado y evaluación:** `creacion_modelo.py`, `modelo_regresion.py`, `modelo_series_temporales.py`, `metricas.py`, `info_modelo.py`.
- **Persistencia:** `guardar_modelo.py`, `cargar_modelo.py`.
- **Interfaz gráfica (GUI):** `gui_minima.py`, `gui_app.py`, `gui_carga_demanda.py`, `ventana_temporal.py`, `gui_selector_modelo.py`, `curva_prevista.py`, `visualizador_demanda.py`, `granularidad_temporal.py`, `ux_feedback.py`.

## 2. Módulos clave y responsabilidades
- `src/carga_datos.py`: importa archivos `.csv`, detecta separador/codificación, convierte fechas y valores numéricos, detecta huecos temporales/NaN y previsualiza filas.
- `src/guardar_modelo.py`: serializa en disco con `joblib.dump()` un diccionario ("paquete") con el modelo y sus metadatos, asegurando extensión `.joblib`.
- `src/cargar_modelo.py`: lista modelos en `models/` (`.joblib` o `.pkl`), valida el paquete y lo carga con `joblib.load()` o `pickle.load()`, mostrando metadatos con `mostrar_info_modelo()`.

## 3. Formato del paquete de modelo
El archivo guardado en `models/` (o ruta elegida por el usuario) contiene un `dict` con estas claves obligatorias:

```python
{
    "modelo": <objeto entrenado con .predict()>,
    "descripcion": {
        "paso_temporal": "<ej. 1h o 5min>",
        "variable": "<ej. demanda_real>",
    },
    "metodo": {
        "nombre": "<ej. RandomForestRegressor>",
        "hiperparametros": { ... },
    },
    "metricas": {
        "MAE": 0.0,
        "RMSE": 0.0,
        "MAPE": 0.0,
    },
}