"""Aplicación GUI principal para previsión de demanda eléctrica (Tareas #65, #66 y #67)."""

import inspect
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

import src.preprocesado as mod_preprocesado
import src.separacion as mod_separacion
from src.carga_datos import importar_csv
from src.modelo_regresion import generar_caracteristicas_temporales


def _ejecutar_preprocesado_compatible(df: pd.DataFrame, estrategia: str) -> pd.DataFrame:
    """Invoca la función disponible en src/preprocesado.py adaptándose a su firma."""
    candidatas = ["preprocesar_datos", "limpiar_datos", "tratar_nulos", "imputar_nulos"]
    for nombre in candidatas:
        fn = getattr(mod_preprocesado, nombre, None)
        if callable(fn):
            params = inspect.signature(fn).parameters
            if "metodo" in params:
                return fn(df, metodo=estrategia)
            if "estrategia" in params:
                return fn(df, estrategia=estrategia)
            return fn(df)

    df_limpio = df.copy()
    if estrategia == "eliminar":
        return df_limpio.dropna()
    if estrategia == "mediana":
        return df_limpio.fillna(df_limpio.median(numeric_only=True))
    return df_limpio.fillna(df_limpio.mean(numeric_only=True))


def _ejecutar_separacion_compatible(
    df: pd.DataFrame, proporcion_test: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Invoca la función de separación temporal disponible en src/separacion.py."""
    candidatas = ["separar_train_test", "dividir_train_test", "dividir_datos", "split_temporal"]
    for nombre in candidatas:
        fn = getattr(mod_separacion, nombre, None)
        if callable(fn):
            params = inspect.signature(fn).parameters
            if "proporcion_test" in params:
                res = fn(df, proporcion_test=proporcion_test)
            elif "test_size" in params:
                res = fn(df, test_size=proporcion_test)
            elif "porcentaje_test" in params:
                res = fn(df, porcentaje_test=proporcion_test)
            else:
                res = fn(df)
            if isinstance(res, tuple) and len(res) == 2:
                return res[0], res[1]

    indice_corte = int(len(df) * (1.0 - proporcion_test))
    if indice_corte <= 0 or indice_corte >= len(df):
        raise ValueError("La proporción de test deja un conjunto vacío.")
    return df.iloc[:indice_corte].copy(), df.iloc[indice_corte:].copy()


class AplicacionPrevisionGUI(tk.Tk):
    """Interfaz gráfica principal para operadores autorizados (Modo Privado)."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Sistema Privado de Previsión de Demanda Eléctrica — REE / MLSoft")
        self.geometry("960x660")
        self.minsize(860, 580)

        self.df_raw: pd.DataFrame | None = None
        self.df_preprocesado: pd.DataFrame | None = None
        self.df_train: pd.DataFrame | None = None
        self.df_test: pd.DataFrame | None = None
        self.columnas_entrada: list[str] = []
        self.columna_salida: str = ""
        self.modelo_actual = None
        self.metricas_actuales: dict[str, float] | None = None

        self._construir_cabecera()
        self._construir_navegacion()
        self._construir_barra_estado()

    def _construir_cabecera(self) -> None:
        cabecera = ttk.Frame(self, padding=(16, 12))
        cabecera.pack(fill=tk.X)

        ttk.Label(
            cabecera,
            text="Modo Privado — Creación, Entrenamiento y Evaluación de Modelos",
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor=tk.W)
        ttk.Label(
            cabecera,
            text="Flujo operativo: 1) Carga, preprocesado y variables  →  2) Entrenamiento y test  →  3) Gráfica y ficha",
            foreground="#4a5568",
        ).pack(anchor=tk.W, pady=(2, 0))

    def _construir_navegacion(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)

        self.tab_datos = ttk.Frame(self.notebook, padding=14)
        self.tab_modelo = ttk.Frame(self.notebook, padding=14)
        self.tab_visualizacion = ttk.Frame(self.notebook, padding=14)

        self.notebook.add(self.tab_datos, text="  1. Datos y Selección de Variables  ")
        self.notebook.add(self.tab_modelo, text="  2. Entrenamiento y Evaluación  ")
        self.notebook.add(self.tab_visualizacion, text="  3. Gráfica y Ficha del Modelo  ")

        self._construir_pantalla_datos()
        self._construir_placeholders_siguientes_tareas()
        self.notebook.bind("<<NotebookTabChanged>>", self._al_cambiar_pantalla)

    def _construir_barra_estado(self) -> None:
        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, side=tk.BOTTOM)
        barra = ttk.Frame(self, padding=(14, 6))
        barra.pack(fill=tk.X, side=tk.BOTTOM)

        self.var_estado = tk.StringVar(value="Listo. Selecciona un dataset CSV para comenzar.")
        ttk.Label(barra, textvariable=self.var_estado, foreground="#1f4e78").pack(side=tk.LEFT)

    def navegar_a(self, indice_pantalla: int) -> None:
        if 0 <= indice_pantalla < self.notebook.index("end"):
            self.notebook.select(indice_pantalla)

    def _al_cambiar_pantalla(self, _event=None) -> None:
        indice = self.notebook.index(self.notebook.select())
        nombres = [
            "Pantalla 1/3: Datos y Selección de Variables.",
            "Pantalla 2/3: Entrenamiento y Evaluación del Modelo.",
            "Pantalla 3/3: Gráfica de Demanda y Ficha Técnica.",
        ]
        if 0 <= indice < len(nombres):
            self.var_estado.set(nombres[indice])

    # ------------------------------------------------------------------
    # TAREAS #66 y #67: Carga, preprocesado, separación y columnas
    # ------------------------------------------------------------------
    def _construir_pantalla_datos(self) -> None:
        marco_carga = ttk.LabelFrame(
            self.tab_datos, text="Paso 1.1 — Carga de Dataset (CSV)", padding=10
        )
        marco_carga.pack(fill=tk.X, pady=(0, 10))

        ruta_defecto = (
            "data/Dataset_Prevision_Demanda.csv"
            if Path("data/Dataset_Prevision_Demanda.csv").exists()
            else ""
        )
        self.var_ruta_csv = tk.StringVar(value=ruta_defecto)

        ttk.Entry(marco_carga, textvariable=self.var_ruta_csv, width=68).pack(
            side=tk.LEFT, padx=(0, 8), fill=tk.X, expand=True
        )
        ttk.Button(marco_carga, text="Examinar...", command=self._seleccionar_csv).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(marco_carga, text="Cargar CSV", command=self._cargar_dataset).pack(
            side=tk.LEFT
        )

        marco_prep = ttk.LabelFrame(
            self.tab_datos, text="Paso 1.2 — Preprocesado y Variables Temporales", padding=10
        )
        marco_prep.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(marco_prep, text="Tratamiento de valores nulos:").pack(side=tk.LEFT, padx=(0, 8))
        self.var_estrategia_nulos = tk.StringVar(value="media")
        ttk.Combobox(
            marco_prep,
            textvariable=self.var_estrategia_nulos,
            values=["media", "mediana", "eliminar"],
            state="readonly",
            width=14,
        ).pack(side=tk.LEFT, padx=(0, 14))

        self.var_generar_features = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            marco_prep,
            text="Generar variables temporales (hora, día semana, retardos)",
            variable=self.var_generar_features,
        ).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Button(
            marco_prep, text="Aplicar Preprocesado", command=self._aplicar_preprocesado
        ).pack(side=tk.RIGHT)

        marco_cols = ttk.LabelFrame(
            self.tab_datos,
            text="Paso 1.3 — Selección de Columnas de Entrada (X) y Salida (Y)",
            padding=10,
        )
        marco_cols.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        col_izq = ttk.Frame(marco_cols)
        col_izq.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        ttk.Label(
            col_izq, text="Columnas de entrada (selección múltiple):", font=("Segoe UI", 9, "bold")
        ).pack(anchor=tk.W, pady=(0, 4))

        frame_list = ttk.Frame(col_izq)
        frame_list.pack(fill=tk.BOTH, expand=True)

        self.listbox_entradas = tk.Listbox(
            frame_list, selectmode=tk.MULTIPLE, exportselection=False, height=8
        )
        scrollbar = ttk.Scrollbar(frame_list, orient=tk.VERTICAL, command=self.listbox_entradas.yview)
        self.listbox_entradas.config(yscrollcommand=scrollbar.set)
        self.listbox_entradas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        col_der = ttk.Frame(marco_cols)
        col_der.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(
            col_der, text="Columna de salida (variable objetivo):", font=("Segoe UI", 9, "bold")
        ).pack(anchor=tk.W, pady=(0, 4))

        self.var_columna_salida = tk.StringVar()
        self.combo_salida = ttk.Combobox(
            col_der, textvariable=self.var_columna_salida, state="readonly", width=30
        )
        self.combo_salida.pack(anchor=tk.W, pady=(0, 12))

        ttk.Label(
            col_der,
            text="Proporción conjunto de Test (ej. 0.2 = 20 %):",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W, pady=(0, 4))

        self.var_prop_test = tk.StringVar(value="0.2")
        ttk.Entry(col_der, textvariable=self.var_prop_test, width=12).pack(anchor=tk.W, pady=(0, 12))

        self.lbl_resumen_datos = ttk.Label(
            col_der,
            text="Estado dataset: pendiente de carga y separación.",
            foreground="#4a5568",
            wraplength=340,
        )
        self.lbl_resumen_datos.pack(anchor=tk.W, pady=(4, 0))

        pie_datos = ttk.Frame(self.tab_datos)
        pie_datos.pack(fill=tk.X)

        ttk.Button(
            pie_datos,
            text="Confirmar Columnas y Separar Train/Test",
            command=self._confirmar_y_separar,
        ).pack(side=tk.LEFT)

        ttk.Button(
            pie_datos,
            text="Siguiente: Entrenamiento y Evaluación →",
            command=lambda: self.navegar_a(1),
        ).pack(side=tk.RIGHT)

    def _construir_placeholders_siguientes_tareas(self) -> None:
        # ── Pestaña 2: Entrenamiento y Evaluación ──────────────────────
        marco_cfg = ttk.LabelFrame(
            self.tab_modelo, text="Paso 2.1 — Configuración del Modelo", padding=10
        )
        marco_cfg.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(marco_cfg, text="Algoritmo:").pack(side=tk.LEFT, padx=(0, 8))
        self.var_algoritmo = tk.StringVar(value="Regresión Lineal")
        ttk.Combobox(
            marco_cfg,
            textvariable=self.var_algoritmo,
            values=["Regresión Lineal", "Ridge", "Random Forest"],
            state="readonly",
            width=22,
        ).pack(side=tk.LEFT, padx=(0, 16))

        ttk.Button(
            marco_cfg, text="1. Entrenar Modelo (Train)", command=self._entrenar_modelo
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            marco_cfg, text="2. Evaluar en Test", command=self._evaluar_modelo
        ).pack(side=tk.LEFT)

        marco_met = ttk.LabelFrame(
            self.tab_modelo, text="Paso 2.2 — Métricas de Evaluación (Conjunto de Test)", padding=10
        )
        marco_met.pack(fill=tk.X, pady=(0, 10))

        self.var_mae = tk.StringVar(value="—")
        self.var_rmse = tk.StringVar(value="—")
        self.var_r2 = tk.StringVar(value="—")
        self.var_mape = tk.StringVar(value="—")

        for idx, (titulo, var) in enumerate(
            [
                ("MAE (MW):", self.var_mae),
                ("RMSE (MW):", self.var_rmse),
                ("R²:", self.var_r2),
                ("MAPE (%):", self.var_mape),
            ]
        ):
            ttk.Label(marco_met, text=titulo, font=("Segoe UI", 9, "bold")).grid(
                row=0, column=idx * 2, sticky=tk.W, padx=(12 if idx else 4, 4), pady=4
            )
            ttk.Label(marco_met, textvariable=var, foreground="#1f4e78", font=("Segoe UI", 10)).grid(
                row=0, column=idx * 2 + 1, sticky=tk.W, padx=(0, 16), pady=4
            )

        marco_res = ttk.LabelFrame(
            self.tab_modelo, text="Resumen del Entrenamiento y Evaluación", padding=10
        )
        marco_res.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.txt_resumen_modelo = tk.Text(
            marco_res, height=10, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 9)
        )
        self.txt_resumen_modelo.pack(fill=tk.BOTH, expand=True)

        nav_mod = ttk.Frame(self.tab_modelo)
        nav_mod.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(
            nav_mod, text="← Anterior: Datos y Variables", command=lambda: self.navegar_a(0)
        ).pack(side=tk.LEFT)
        ttk.Button(
            nav_mod, text="Siguiente: Gráfica y Ficha →", command=lambda: self.navegar_a(2)
        ).pack(side=tk.RIGHT)

        # ── Pestaña 3: Placeholder ─────────────────────────────────────
        marco_vis = ttk.LabelFrame(
            self.tab_visualizacion,
            text="Curva de Demanda y Ventanas de Información del Modelo",
            padding=16,
        )
        marco_vis.pack(fill=tk.BOTH, expand=True)
        ttk.Label(
            marco_vis,
            text="Contenedor preparado para visualizar la serie predicha vs real y consultar descripción, hiperparámetros y métricas.",
        ).pack(anchor=tk.W)

        nav_vis = ttk.Frame(self.tab_visualizacion)
        nav_vis.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(
            nav_vis, text="← Anterior: Entrenamiento y Evaluación", command=lambda: self.navegar_a(1)
        ).pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Manejadores de eventos
    # ------------------------------------------------------------------
    def _seleccionar_csv(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Seleccionar dataset CSV",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if ruta:
            self.var_ruta_csv.set(ruta)

    def _cargar_dataset(self) -> None:
        ruta = self.var_ruta_csv.get().strip()
        if not ruta:
            messagebox.showwarning("Ruta vacía", "Selecciona primero un archivo CSV.")
            return
        try:
            self.df_raw = importar_csv(ruta)
            self.df_preprocesado = None
            self.df_train = None
            self.df_test = None
            self._actualizar_selectores_columnas(self.df_raw)
            self.lbl_resumen_datos.config(
                text=f"Dataset cargado: {len(self.df_raw)} filas, {len(self.df_raw.columns)} columnas."
            )
            self.var_estado.set(f"CSV cargado correctamente ({len(self.df_raw)} registros).")
            messagebox.showinfo("Carga completada", f"Se han cargado {len(self.df_raw)} registros.")
        except Exception as exc:
            messagebox.showerror("Error al cargar CSV", str(exc))
            self.var_estado.set("Error en la carga del CSV.")

    def _aplicar_preprocesado(self) -> None:
        if self.df_raw is None:
            messagebox.showwarning("Sin datos", "Carga primero un dataset CSV antes de preprocesar.")
            return
        try:
            df_proc = _ejecutar_preprocesado_compatible(
                self.df_raw, self.var_estrategia_nulos.get()
            )
            if self.var_generar_features.get() and "demanda_real" in df_proc.columns:
                df_proc = generar_caracteristicas_temporales(df_proc)

            self.df_preprocesado = df_proc
            self._actualizar_selectores_columnas(df_proc)
            self.lbl_resumen_datos.config(
                text=f"Preprocesado aplicado: {len(df_proc)} filas válidas, {len(df_proc.columns)} variables disponibles."
            )
            self.var_estado.set("Preprocesado completado correctamente.")
            messagebox.showinfo(
                "Preprocesado completado",
                f"Datos limpios listos ({len(df_proc)} filas y {len(df_proc.columns)} columnas).",
            )
        except Exception as exc:
            messagebox.showerror("Error en preprocesado", str(exc))
            self.var_estado.set("Error durante el preprocesado.")

    def _actualizar_selectores_columnas(self, df: pd.DataFrame) -> None:
        columnas = list(df.columns)
        self.combo_salida["values"] = columnas
        if "demanda_real" in columnas:
            self.var_columna_salida.set("demanda_real")
        elif columnas:
            self.var_columna_salida.set(columnas[0])

        self.listbox_entradas.delete(0, tk.END)
        for idx, col in enumerate(columnas):
            self.listbox_entradas.insert(tk.END, col)
            if col != self.var_columna_salida.get():
                self.listbox_entradas.selection_set(idx)

    def _confirmar_y_separar(self) -> None:
        if self.df_preprocesado is None:
            messagebox.showwarning(
                "Preprocesado pendiente",
                "Aplica primero el preprocesado sobre el dataset cargado.",
            )
            return

        indices_sel = self.listbox_entradas.curselection()
        entradas = [self.listbox_entradas.get(i) for i in indices_sel]
        salida = self.var_columna_salida.get().strip()

        if not salida:
            messagebox.showwarning("Columna salida", "Selecciona una columna de salida.")
            return
        if not entradas:
            messagebox.showwarning("Columnas entrada", "Selecciona al menos una columna de entrada.")
            return
        if salida in entradas:
            messagebox.showerror(
                "Selección inválida",
                f"La columna de salida '{salida}' no puede estar también entre las entradas.",
            )
            return

        try:
            prop_test = float(self.var_prop_test.get().replace(",", "."))
            if not (0.05 <= prop_test <= 0.5):
                raise ValueError("La proporción de test debe estar entre 0.05 y 0.50.")

            columnas_necesarias = entradas + [salida]
            df_filtrado = self.df_preprocesado[columnas_necesarias].dropna()
            train_df, test_df = _ejecutar_separacion_compatible(df_filtrado, prop_test)

            self.columnas_entrada = entradas
            self.columna_salida = salida
            self.df_train = train_df
            self.df_test = test_df

            self.lbl_resumen_datos.config(
                text=(
                    f"Listo para entrenar — Entradas ({len(entradas)}): {', '.join(entradas[:4])}"
                    f"{'...' if len(entradas) > 4 else ''} | Salida: {salida} | "
                    f"Train: {len(train_df)} filas | Test: {len(test_df)} filas."
                )
            )
            self.var_estado.set(
                f"Separación completada: {len(train_df)} train / {len(test_df)} test."
            )
            messagebox.showinfo(
                "Conjuntos preparados",
                f"Variables seleccionadas y datos divididos:\n- Train: {len(train_df)} registros\n- Test: {len(test_df)} registros",
            )
        except Exception as exc:
            messagebox.showerror("Error en selección / separación", str(exc))

    def _escribir_resumen_modelo(self, texto: str) -> None:
        self.txt_resumen_modelo.config(state=tk.NORMAL)
        self.txt_resumen_modelo.delete("1.0", tk.END)
        self.txt_resumen_modelo.insert(tk.END, texto)
        self.txt_resumen_modelo.config(state=tk.DISABLED)

    def _entrenar_modelo(self) -> None:
        if self.df_train is None or not self.columnas_entrada or not self.columna_salida:
            messagebox.showwarning(
                "Datos pendientes",
                "Completa primero la carga, el preprocesado y la separación Train/Test en la pestaña 1.",
            )
            return

        algo = self.var_algoritmo.get()
        X_train = self.df_train[self.columnas_entrada].to_numpy(dtype=float)
        y_train = self.df_train[self.columna_salida].to_numpy(dtype=float)

        try:
            if algo == "Regresión Lineal":
                try:
                    from sklearn.linear_model import LinearRegression

                    modelo = LinearRegression().fit(X_train, y_train)
                except ImportError:
                    X_b = np.column_stack([np.ones(len(X_train)), X_train])
                    coef, *_ = np.linalg.lstsq(X_b, y_train, rcond=None)
                    modelo = ("ols_numpy", coef)
            elif algo == "Ridge":
                from sklearn.linear_model import Ridge

                modelo = Ridge(alpha=1.0).fit(X_train, y_train)
            else:
                from sklearn.ensemble import RandomForestRegressor

                modelo = RandomForestRegressor(
                    n_estimators=100, random_state=42, n_jobs=-1
                ).fit(X_train, y_train)

            self.modelo_actual = modelo
            self.metricas_actuales = None
            resumen = (
                f"Estado: Modelo entrenado correctamente.\n"
                f"Algoritmo: {algo}\n"
                f"Variable objetivo (Y): {self.columna_salida}\n"
                f"Variables de entrada (X, {len(self.columnas_entrada)}): "
                f"{', '.join(self.columnas_entrada)}\n"
                f"Registros de entrenamiento: {len(self.df_train)}\n"
                f"Registros de test disponibles: {len(self.df_test) if self.df_test is not None else 0}\n\n"
                f"Pulsa '2. Evaluar en Test' para calcular las métricas."
            )
            self._escribir_resumen_modelo(resumen)
            self.var_estado.set(f"Modelo '{algo}' entrenado con {len(self.df_train)} registros.")
            messagebox.showinfo("Entrenamiento completado", f"Modelo '{algo}' entrenado correctamente.")
        except Exception as exc:
            messagebox.showerror("Error al entrenar", str(exc))
            self.var_estado.set("Error durante el entrenamiento del modelo.")

    def _evaluar_modelo(self) -> None:
        if self.modelo_actual is None:
            messagebox.showwarning("Sin modelo", "Entrena primero el modelo con el conjunto de Train.")
            return
        if self.df_test is None:
            messagebox.showwarning("Sin conjunto de test", "No hay datos de test disponibles.")
            return

        X_test = self.df_test[self.columnas_entrada].to_numpy(dtype=float)
        y_test = self.df_test[self.columna_salida].to_numpy(dtype=float)

        try:
            if isinstance(self.modelo_actual, tuple) and self.modelo_actual[0] == "ols_numpy":
                coef = self.modelo_actual[1]
                y_pred = np.column_stack([np.ones(len(X_test)), X_test]) @ coef
            else:
                y_pred = np.asarray(self.modelo_actual.predict(X_test), dtype=float)

            err = y_test - y_pred
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            ss_res = float(np.sum(err ** 2))
            ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            mask = np.abs(y_test) > 1e-8
            mape = float(np.mean(np.abs(err[mask] / y_test[mask])) * 100.0) if np.any(mask) else 0.0

            self.metricas_actuales = {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}
            self.var_mae.set(f"{mae:.2f}")
            self.var_rmse.set(f"{rmse:.2f}")
            self.var_r2.set(f"{r2:.4f}")
            self.var_mape.set(f"{mape:.2f} %")

            resumen = (
                f"Estado: Evaluación completada sobre el conjunto de test.\n"
                f"Algoritmo: {self.var_algoritmo.get()}\n"
                f"Variable objetivo (Y): {self.columna_salida}\n"
                f"Variables de entrada (X, {len(self.columnas_entrada)}): "
                f"{', '.join(self.columnas_entrada)}\n"
                f"Filas Train / Test: {len(self.df_train)} / {len(self.df_test)}\n\n"
                f"Resultados en Test:\n"
                f"  - MAE  : {mae:.2f} MW\n"
                f"  - RMSE : {rmse:.2f} MW\n"
                f"  - R²   : {r2:.4f}\n"
                f"  - MAPE : {mape:.2f} %\n"
            )
            self._escribir_resumen_modelo(resumen)
            self.var_estado.set(
                f"Evaluación completada — MAE: {mae:.2f} MW | RMSE: {rmse:.2f} MW | MAPE: {mape:.2f} %"
            )
        except Exception as exc:
            messagebox.showerror("Error al evaluar", str(exc))
            self.var_estado.set("Error durante la evaluación del modelo.")


if __name__ == "__main__":
    app = AplicacionPrevisionGUI()
    app.mainloop()