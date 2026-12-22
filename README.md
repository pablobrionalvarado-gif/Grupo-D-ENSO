# Sistema de Previsión de Demanda Eléctrica (Grupo D — ENSO)

Aplicación de escritorio en **Python / Tkinter** desarrollada para apoyar la operación del sistema eléctrico (REE / CECOEL / MLSoft). Permite cargar y preprocesar históricos de demanda en CSV, entrenar y evaluar modelos predictivos, comparar las curvas de demanda (real instantánea, programada y prevista) con distinta granularidad temporal y optimizar hiperparámetros.

## Funcionalidades principales

- **Gestión de datos y variables (US #4):**
  - Carga de datasets CSV, tratamiento de valores nulos y generación de características temporales.
  - Selección interactiva de columnas de entrada (`X`) y salida (`Y`), y separación temporal en `train` / `test`.
  - Entrenamiento, evaluación y visualización de métricas y ficha del modelo.
- **Visualizador de demanda (US #5):**
  - Carga de CSV con demanda real y programada y construcción de la ventana temporal.
  - Selector de modelo predictivo guardado y generación de la curva prevista.
  - Cuatro gráficas simultáneas en cuadrícula 2×2 (real, programada, prevista y comparativa superpuesta) con selector de granularidad independiente (*Original*, *15 min*, *Horaria*, *Diaria*, *Semanal*, *Mensual*).
  - Componentes de retroalimentación visual (UX) con estados de información, carga, éxito, aviso y error.
- **Optimizador de modelos (US #6):**
  - Separación incremental (`train` / `validación` / `test`) y ajuste de hiperparámetros.

## Estructura principal del proyecto

```text
Grupo-D-ENSO/
├── data/                         # Datasets de ejemplo (CSV)
├── models/                       # Modelos entrenados guardados
├── src/
│   ├── gui_app.py                # Aplicación principal GUI y navegación
│   ├── carga_datos.py            # Importación de archivos CSV
│   ├── preprocesado.py           # Limpieza y preprocesado de datos
│   ├── separacion.py             # División temporal train / test
│   ├── modelo_regresion.py       # Características temporales y modelado
│   ├── cargar_modelo.py          # Carga de modelos guardados
│   ├── gui_carga_demanda.py      # Menú de carga CSV (real y programada)
│   ├── ventana_temporal.py       # Construcción de la ventana temporal
│   ├── gui_selector_modelo.py    # Selector de modelo predictivo
│   ├── curva_prevista.py         # Generación de la curva de demanda prevista
│   ├── visualizador_demanda.py   # Panel con las 4 gráficas matplotlib
│   ├── granularidad_temporal.py  # Selector de granularidad por gráfica
│   └── ux_feedback.py            # Barra de estado y mensajes UX
├── tests/                        # Pruebas automatizadas (pytest)
└── README.md
```

## Requisitos e instalación

1. **Requisitos previos:** Python 3.10 o superior (con `tkinter` disponible) y Git.
2. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/pablobrionalvarado-gif/Grupo-D-ENSO.git
   cd Grupo-D-ENSO
   ```
3. **Crear y activar un entorno virtual (recomendado):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   *(En Linux/macOS: `source .venv/bin/activate`)*
4. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Si no existe `requirements.txt`, las librerías principales son `pandas`, `numpy`, `matplotlib` y `pytest`.)*

## Ejecución

Desde la raíz del proyecto, lanza la aplicación principal:

```bash
python -m src.gui_app
```

También puedes probar de forma independiente los módulos del visualizador:

```bash
python -m src.gui_carga_demanda       # Menú de carga CSV de demanda
python -m src.ventana_temporal        # Prueba rápida de ventana temporal
python -m src.gui_selector_modelo     # Selector de modelo predictivo
python -m src.curva_prevista          # Prueba rápida de curva prevista
python -m src.visualizador_demanda    # Demo 4 gráficas de demanda
python -m src.granularidad_temporal   # Demo granularidad por gráfica
python -m src.ux_feedback             # Demo mensajes y retroalimentación UX
```

## Pruebas

Para ejecutar la suite de tests automatizados:

```bash
pytest
```

## Equipo

- **Grupo D** — Ingeniería de Software (ENSO)
  - Pablo Brión
  - Pablo Caínzos
  - Nicolás Cramer
  - Diego Álvarez