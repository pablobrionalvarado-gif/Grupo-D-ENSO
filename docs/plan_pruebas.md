# Plan de Pruebas Funcionales — Sistema de Previsión de Demanda Eléctrica

## 1. Objetivo y Alcance
Este documento establece el plan de pruebas funcionales y automatizadas previas a la *release* del sistema de previsión de demanda eléctrica. Su objetivo es validar que todas las funcionalidades desarrolladas a lo largo de las historias de usuario (HUs) cumplen con los criterios de aceptación, cubriendo tanto escenarios nominales (**positivos**) como el manejo controlado de errores ante entradas inválidas (**negativos**).

---

## 2. Identificación de Funcionalidades Clave (Trazabilidad por HU)
Tras revisar las historias de usuario implementadas en el código fuente (`src/`), se identifican cinco bloques funcionales clave que deben ser verificados antes de la *release*:

| ID | Funcionalidad Clave | Módulo(s) en `src/` | Descripción Funcional |
| :--- | :--- | :--- | :--- |
| **F-01** | Carga y validación de datos CSV | `src/carga_datos.py` | Lectura eficiente de archivos `.csv`, detección automática de separador y codificación, parseo de fechas y valores numéricos, y detección de huecos temporales (`NaN`). |
| **F-02** | Preprocesado y limpieza de datos | `src/preprocesado.py` | Tratamiento de valores inexistentes (`NaN`) mediante eliminación o imputación estadística (media, mediana, interpolación) manteniendo la coherencia del índice temporal. |
| **F-03** | División temporal Train/Test | `src/separacion.py` | Partición cronológica de la serie histórica en conjuntos de entrenamiento y prueba evitando fuga de datos futuros (*data leakage*). |
| **F-04** | Modelos predictivos, predicciones y métricas | `src/modelo_regresion.py`, `src/modelo_series_temporales.py`, `src/metricas.py` | Generación de características temporales, entrenamiento de modelos de regresión (Ridge, Random Forest) y series temporales (Holt-Winters, ARIMA), generación de pronósticos y cálculo de métricas (MAE, RMSE, MAPE). |
| **F-05** | Guardado y carga de modelos | `src/guardar_modelo.py`, `src/cargar_modelo.py`, `src/info_modelo.py` | Serialización en disco (`.joblib`) del modelo entrenado junto con sus metadatos (`descripcion`, `metodo`, `metricas`), recuperación posterior y visualización por consola. |

---

## 3. Casos de Prueba Funcionales

### 3.1. Carga de Datos CSV (F-01)
| ID Caso | Tipo | Acción del Usuario / Sistema | Resultado Esperado |
| :--- | :--- | :--- | :--- |
| **CP-01** | Positivo | Importar el archivo válido `data/Dataset_Prevision_Demanda.csv` mediante `importar_csv()`. | Devuelve un `pd.DataFrame` ordenado por índice `DatetimeIndex` (`fecha`) con la columna numérica `demanda_real` sin errores. |
| **CP-02** | Negativo | Intentar importar un archivo con extensión distinta de `.csv` (por ejemplo, `.txt` o `.xlsx`). | Lanza `ErrorImportacion` indicando que el archivo debe tener extensión `.csv`. |
| **CP-03** | Negativo | Intentar importar un archivo inexistente, vacío o sin columna de demanda real. | Lanza `ErrorImportacion` con un mensaje descriptivo claro sin producir una caída no controlada. |

### 3.2. Preprocesado y Separación Temporal (F-02 y F-03)
| ID Caso | Tipo | Acción del Usuario / Sistema | Resultado Esperado |
| :--- | :--- | :--- | :--- |
| **CP-04** | Positivo | Aplicar preprocesado sobre una serie con valores `NaN` seleccionando imputación por media/mediana o eliminación. | El `DataFrame` resultante no contiene valores `NaN` en `demanda_real` y conserva un índice temporal válido. |
| **CP-05** | Negativo | Ejecutar preprocesado o separación sobre un `DataFrame` vacío o sin la columna obligatoria `demanda_real`. | Lanza una excepción controlada (`ValueError` / `KeyError`) informando del problema en los datos de entrada. |
| **CP-06** | Positivo | Dividir una serie temporal en entrenamiento y prueba (ej. 80 % / 20 %). | Todas las fechas de entrenamiento son estrictamente anteriores a las de prueba y la suma de filas coincide con el total. |

### 3.3. Modelos Predictivos, Predicciones y Métricas (F-04)
| ID Caso | Tipo | Acción del Usuario / Sistema | Resultado Esperado |
| :--- | :--- | :--- | :--- |
| **CP-07** | Positivo | Generar características temporales, entrenar `entrenar_modelo_regresion()` (`random_forest` y `ridge`) y predecir con `predecir_regresion()`. | El modelo se ajusta correctamente y devuelve un array `numpy` unidimensional con tantas predicciones como filas tenga `X_test`, sin valores `NaN`. |
| **CP-08** | Positivo | Entrenar modelos de series temporales (`entrenar_suavizado_exponencial` y `entrenar_arima`) y generar predicciones para un horizonte `pasos=24`. | Devuelve un array de 24 valores numéricos finitos coherentes con la escala de la demanda real. |
| **CP-09** | Negativo | Llamar a `entrenar_modelo_regresion()` con un tipo de modelo no soportado (ej. `"red_neuronal"`) o un `DataFrame` sin `demanda_real`. | Lanza `ValueError` indicando el tipo no soportado o la ausencia de la columna requerida. |
| **CP-10** | Negativo | Llamar a `predecir_serie_temporal()` con `pasos <= 0` o a `calcular_metricas()` con arrays de distinto tamaño o con `NaN`. | Lanza `ValueError` descriptivo impidiendo predicciones o métricas inválidas. |
| **CP-11** | Positivo | Evaluar predicciones válidas mediante `calcular_metricas(y_real, y_pred)`. | Devuelve un diccionario con las claves `MAE`, `RMSE` y `MAPE` con valores numéricos (`float`) mayores o iguales a cero. |

### 3.4. Guardado y Carga de Modelos (F-05)
| ID Caso | Tipo | Acción del Usuario / Sistema | Resultado Esperado |
| :--- | :--- | :--- | :--- |
| **CP-12** | Positivo | Guardar un modelo entrenado con `guardar_modelo()` junto con `descripcion`, `metodo` y `metricas`, cargarlo desde disco y mostrar su información con `mostrar_info_modelo()`. | Se crea el fichero `.joblib`, se recupera el diccionario íntegro y se muestran por consola descripción, hiperparámetros y métricas. |
| **CP-13** | Negativo | Intentar guardar un modelo `None` o cargar un archivo `.joblib` inexistente, corrupto o sin las claves obligatorias. | Lanza `ValueError` (o error controlado de lectura) mostrando un mensaje claro sin bloquear la aplicación. |

---

## 4. Ejecución, Registro de Resultados e Integración Continua (CI)
1. **Automatización con `pytest` y GitHub Actions:** Los casos automatizados (`CP-01` a `CP-13`) se implementan en el directorio `tests/` bajo `pytest` y se ejecutan automáticamente mediante un flujo de trabajo de **GitHub Actions** en cada `push` o `pull request` que afecte a `src/` en la rama `main`.
2. **Ejecución Manual y Reporte Final:** Antes de publicar la *release*, el equipo ejecutará manualmente la batería completa (`pytest -v`), documentará los resultados obtenidos (`PASS` / `FAIL`) en el informe final de pruebas (`docs/informe_pruebas.md`), corregirá cualquier fallo detectado y realizará una última ejecución de verificación.