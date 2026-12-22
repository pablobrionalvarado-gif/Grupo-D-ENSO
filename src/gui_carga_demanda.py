"""Menú de carga de CSV con demanda real y programada (Tarea #56)."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import pandas as pd

from src.carga_datos import importar_csv


class PanelCargaDemanda(ttk.LabelFrame):
    """Panel Tkinter para cargar y validar un CSV con demanda real y programada."""

    COLUMNAS_REQUERIDAS = ("demanda_real", "demanda_programada")

    def __init__(
        self,
        parent: tk.Misc,
        on_datos_cargados: Callable[[pd.DataFrame, str], None] | None = None,
    ) -> None:
        super().__init__(
            parent,
            text="Carga de Datos — Demanda Real y Programada (CSV)",
            padding=12,
        )
        self.on_datos_cargados = on_datos_cargados
        self.df_cargado: pd.DataFrame | None = None

        ruta_defecto = (
            "data/Dataset_Prevision_Demanda.csv"
            if Path("data/Dataset_Prevision_Demanda.csv").exists()
            else ""
        )
        self.var_ruta = tk.StringVar(value=ruta_defecto)
        self.var_estado = tk.StringVar(value="Ningún archivo cargado.")

        self._construir_ui()

    def _construir_ui(self) -> None:
        fila_archivo = ttk.Frame(self)
        fila_archivo.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(fila_archivo, text="Archivo CSV:").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Entry(fila_archivo, textvariable=self.var_ruta, width=56).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8)
        )
        ttk.Button(fila_archivo, text="Examinar...", command=self._examinar_csv).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(fila_archivo, text="Cargar CSV", command=self._cargar_csv).pack(
            side=tk.LEFT
        )

        ttk.Label(self, textvariable=self.var_estado, foreground="#1f4e78").pack(
            anchor=tk.W
        )

    def _examinar_csv(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Seleccionar CSV de demanda real y programada",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if ruta:
            self.var_ruta.set(ruta)

    def _cargar_csv(self) -> None:
        ruta = self.var_ruta.get().strip()
        if not ruta:
            messagebox.showwarning("Ruta vacía", "Selecciona primero un archivo CSV.")
            return

        try:
            df = importar_csv(ruta)
            faltantes = [c for c in self.COLUMNAS_REQUERIDAS if c not in df.columns]
            if faltantes:
                raise ValueError(
                    "El CSV debe incluir las columnas: "
                    f"{', '.join(self.COLUMNAS_REQUERIDAS)}. "
                    f"Faltan: {', '.join(faltantes)}."
                )

            self.df_cargado = df
            self.var_estado.set(
                f"Cargado correctamente: {len(df)} registros ({Path(ruta).name})."
            )
            messagebox.showinfo(
                "Carga completada",
                f"CSV cargado con éxito.\nFilas: {len(df)}\nColumnas: {', '.join(df.columns)}",
            )
            if self.on_datos_cargados is not None:
                self.on_datos_cargados(df, ruta)
        except Exception as exc:
            self.var_estado.set("Error al cargar el archivo CSV.")
            messagebox.showerror("Error de carga", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Visualizador — Menú de Carga CSV (Tarea #56)")
    root.geometry("760x180")
    panel = PanelCargaDemanda(root)
    panel.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
    root.mainloop()