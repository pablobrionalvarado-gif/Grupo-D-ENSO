"""Estructura base de la aplicación GUI y navegación entre pantallas (Tarea #65)."""

import tkinter as tk
from tkinter import ttk


class AplicacionPrevisionGUI(tk.Tk):
    """Ventana principal de la aplicación con navegación modular por pantallas."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Sistema Privado de Previsión de Demanda Eléctrica — REE / MLSoft")
        self.geometry("920x620")
        self.minsize(820, 540)

        # Estado compartido entre pantallas para las tareas #66-#71
        self.df_raw = None
        self.df_preprocesado = None
        self.df_train = None
        self.df_test = None
        self.columnas_entrada: list[str] = []
        self.columna_salida: str = ""
        self.modelo_actual = None
        self.metricas_actuales: dict[str, float] | None = None

        self._construir_cabecera()
        self._construir_navegacion()
        self._construir_barra_estado()

    def _construir_cabecera(self) -> None:
        """Crea la cabecera superior con el título operativo de la aplicación."""
        cabecera = ttk.Frame(self, padding=(16, 12))
        cabecera.pack(fill=tk.X)

        ttk.Label(
            cabecera,
            text="Modo Privado — Creación, Entrenamiento y Evaluación de Modelos",
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor=tk.W)

        ttk.Label(
            cabecera,
            text="Navegación paso a paso:  1. Datos y Variables   →   2. Entrenamiento y Test   →   3. Gráfica e Información",
            foreground="#4a5568",
        ).pack(anchor=tk.W, pady=(2, 0))

    def _construir_navegacion(self) -> None:
        """Configura el contenedor de pantallas (Notebook) y los controles de navegación."""
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)

        # Definición de las 3 pantallas principales
        self.tab_datos = ttk.Frame(self.notebook, padding=16)
        self.tab_modelo = ttk.Frame(self.notebook, padding=16)
        self.tab_visualizacion = ttk.Frame(self.notebook, padding=16)

        self.notebook.add(self.tab_datos, text="  1. Datos y Selección de Variables  ")
        self.notebook.add(self.tab_modelo, text="  2. Entrenamiento y Evaluación  ")
        self.notebook.add(self.tab_visualizacion, text="  3. Gráfica y Ficha del Modelo  ")

        self._inicializar_pantalla_datos()
        self._inicializar_pantalla_modelo()
        self._inicializar_pantalla_visualizacion()

        self.notebook.bind("<<NotebookTabChanged>>", self._al_cambiar_pantalla)

    def _construir_barra_estado(self) -> None:
        """Crea la barra inferior que informa de la pantalla activa y el estado."""
        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, side=tk.BOTTOM)
        barra = ttk.Frame(self, padding=(14, 6))
        barra.pack(fill=tk.X, side=tk.BOTTOM)

        self.var_estado = tk.StringVar(
            value="Pantalla 1/3: Datos y Selección de Variables."
        )
        ttk.Label(barra, textvariable=self.var_estado, foreground="#1f4e78").pack(
            side=tk.LEFT
        )

    def navegar_a(self, indice_pantalla: int) -> None:
        """Cambia a la pantalla indicada por su índice (0, 1 o 2)."""
        if 0 <= indice_pantalla < self.notebook.index("end"):
            self.notebook.select(indice_pantalla)

    def _al_cambiar_pantalla(self, _event=None) -> None:
        """Actualiza la barra de estado al cambiar de pestaña."""
        indice = self.notebook.index(self.notebook.select())
        nombres = [
            "Pantalla 1/3: Datos y Selección de Variables.",
            "Pantalla 2/3: Entrenamiento y Evaluación del Modelo.",
            "Pantalla 3/3: Gráfica de Demanda y Ficha Técnica.",
        ]
        if 0 <= indice < len(nombres):
            self.var_estado.set(nombres[indice])

    # ------------------------------------------------------------------
    # Contenedores estructurales de cada pantalla
    # ------------------------------------------------------------------
    def _inicializar_pantalla_datos(self) -> None:
        self.contenedor_datos = ttk.LabelFrame(
            self.tab_datos,
            text="Gestión de Dataset, Preprocesado y Selección de Columnas",
            padding=16,
        )
        self.contenedor_datos.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            self.contenedor_datos,
            text="Contenedor preparado para carga CSV, preprocesado, separación train/test y selección de variables.",
        ).pack(anchor=tk.W)

        barra_nav = ttk.Frame(self.tab_datos)
        barra_nav.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(
            barra_nav,
            text="Siguiente: Entrenamiento y Evaluación →",
            command=lambda: self.navegar_a(1),
        ).pack(side=tk.RIGHT)

    def _inicializar_pantalla_modelo(self) -> None:
        self.contenedor_modelo = ttk.LabelFrame(
            self.tab_modelo,
            text="Creación, Entrenamiento y Evaluación del Modelo",
            padding=16,
        )
        self.contenedor_modelo.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            self.contenedor_modelo,
            text="Contenedor preparado para entrenar el modelo con train y calcular métricas con test.",
        ).pack(anchor=tk.W)

        barra_nav = ttk.Frame(self.tab_modelo)
        barra_nav.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(
            barra_nav,
            text="← Anterior: Datos y Variables",
            command=lambda: self.navegar_a(0),
        ).pack(side=tk.LEFT)
        ttk.Button(
            barra_nav,
            text="Siguiente: Gráfica y Ficha →",
            command=lambda: self.navegar_a(2),
        ).pack(side=tk.RIGHT)

    def _inicializar_pantalla_visualizacion(self) -> None:
        self.contenedor_visualizacion = ttk.LabelFrame(
            self.tab_visualizacion,
            text="Curva de Demanda y Ventanas de Información del Modelo",
            padding=16,
        )
        self.contenedor_visualizacion.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            self.contenedor_visualizacion,
            text="Contenedor preparado para visualizar la serie predicha vs real y consultar descripción, hiperparámetros y métricas.",
        ).pack(anchor=tk.W)

        barra_nav = ttk.Frame(self.tab_visualizacion)
        barra_nav.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(
            barra_nav,
            text="← Anterior: Entrenamiento y Evaluación",
            command=lambda: self.navegar_a(1),
        ).pack(side=tk.LEFT)


if __name__ == "__main__":
    app = AplicacionPrevisionGUI()
    app.mainloop()