"""Selector de granularidad temporal independiente para cada gráfica (Tarea #61)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Mapping

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.visualizador_demanda import construir_dataframe_demanda

# Etiqueta visible en la GUI -> regla de resampleo de pandas (None = sin agrupar)
GRANULARIDADES: dict[str, str | None] = {
    "Original": None,
    "15 min": "15min",
    "Horaria": "h",
    "Diaria": "D",
    "Semanal": "W",
    "Mensual": "ME",
}

CONFIG_GRAFICAS = [
    ("real", "Demanda Real Instantánea", [("demanda_real", "#1f77b4", "-", "Real")]),
    ("programada", "Demanda Programada", [("demanda_programada", "#ff7f0e", "-", "Programada")]),
    ("prevista", "Demanda Prevista (Modelo)", [("demanda_prevista", "#2ca02c", "-", "Prevista")]),
    (
        "superpuesta",
        "Comparativa: Real vs Programada vs Prevista",
        [
            ("demanda_real", "#1f77b4", "-", "Real"),
            ("demanda_programada", "#ff7f0e", "--", "Programada"),
            ("demanda_prevista", "#2ca02c", "-.", "Prevista"),
        ],
    ),
]


def aplicar_granularidad(df: pd.DataFrame, granularidad: str) -> pd.DataFrame:
    """Agrupa las series numéricas de demanda según la granularidad elegida."""
    if granularidad not in GRANULARIDADES:
        raise ValueError(
            f"Granularidad no válida: '{granularidad}'. "
            f"Opciones: {', '.join(GRANULARIDADES.keys())}."
        )

    regla = GRANULARIDADES[granularidad]
    if regla is None:
        return df.copy()

    columnas_val = [c for c in ("demanda_real", "demanda_programada", "demanda_prevista") if c in df.columns]
    df_idx = df.copy()
    df_idx["fecha"] = pd.to_datetime(df_idx["fecha"])
    df_res = (
        df_idx.set_index("fecha")[columnas_val]
        .resample(regla)
        .mean()
        .dropna(how="all")
        .reset_index()
    )
    return df_res


def _dibujar_grafica(
    fig: Figure,
    df: pd.DataFrame,
    titulo: str,
    series: list[tuple[str, str, str, str]],
    granularidad: str,
) -> None:
    """Redibuja una figura matplotlib con los datos remuestreados."""
    fig.clear()
    ax = fig.add_subplot(111)
    df_g = aplicar_granularidad(df, granularidad)

    for col, color, estilo, etiqueta in series:
        if col in df_g.columns:
            ax.plot(
                df_g["fecha"],
                df_g[col],
                color=color,
                linestyle=estilo,
                linewidth=1.6,
                label=etiqueta,
            )

    ax.set_title(f"{titulo} ({granularidad})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Tiempo", fontsize=8)
    ax.set_ylabel("Demanda (MW)", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()


class PanelCuatroGraficasConGranularidad(ttk.Frame):
    """Cuadrícula 2x2 con selector de granularidad temporal propio en cada gráfica."""

    def __init__(
        self,
        parent: tk.Misc,
        df: pd.DataFrame,
        granularidad_inicial: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.df = df.copy()
        self.figuras: dict[str, Figure] = {}
        self.canvases: dict[str, FigureCanvasTkAgg] = {}
        self.vars_granularidad: dict[str, tk.StringVar] = {}

        opciones = list(GRANULARIDADES.keys())
        posiciones = [(0, 0), (0, 1), (1, 0), (1, 1)]

        for (clave, titulo, series), (fila, col) in zip(CONFIG_GRAFICAS, posiciones):
            marco = ttk.LabelFrame(self, text=titulo, padding=6)
            marco.grid(row=fila, column=col, sticky="nsew", padx=6, pady=6)

            barra = ttk.Frame(marco)
            barra.pack(fill=tk.X, pady=(0, 4))

            ttk.Label(barra, text="Granularidad:").pack(side=tk.LEFT, padx=(0, 6))
            inicial = (granularidad_inicial or {}).get(clave, "Original")
            var_g = tk.StringVar(value=inicial)
            self.vars_granularidad[clave] = var_g

            combo = ttk.Combobox(
                barra,
                textvariable=var_g,
                values=opciones,
                state="readonly",
                width=12,
            )
            combo.pack(side=tk.LEFT)
            combo.bind(
                "<<ComboboxSelected>>",
                lambda _evt, k=clave, t=titulo, s=series: self._actualizar_grafica(k, t, s),
            )

            fig = Figure(figsize=(5.0, 2.9), dpi=100)
            _dibujar_grafica(fig, self.df, titulo, series, inicial)
            canvas = FigureCanvasTkAgg(fig, master=marco)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            self.figuras[clave] = fig
            self.canvases[clave] = canvas

        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

    def _actualizar_grafica(
        self, clave: str, titulo: str, series: list[tuple[str, str, str, str]]
    ) -> None:
        gran = self.vars_granularidad[clave].get()
        _dibujar_grafica(self.figuras[clave], self.df, titulo, series, gran)
        self.canvases[clave].draw()

    def actualizar_datos(self, nuevo_df: pd.DataFrame) -> None:
        """Actualiza el DataFrame base y redibuja las 4 gráficas manteniendo sus selectores."""
        self.df = nuevo_df.copy()
        for clave, titulo, series in CONFIG_GRAFICAS:
            self._actualizar_grafica(clave, titulo, series)

    def cerrar_figuras(self) -> None:
        """Libera la memoria de las figuras matplotlib."""
        for fig in self.figuras.values():
            plt.close(fig)


if __name__ == "__main__":
    fechas_demo = pd.date_range("2026-01-01", periods=24 * 14, freq="h")
    base = 25000 + 2500 * pd.Series(range(len(fechas_demo))).apply(
        lambda i: (i % 24 - 12) / 12
    )
    df_demo = construir_dataframe_demanda(
        fechas_demo,
        demanda_real=base,
        demanda_programada=base + 300,
        demanda_prevista=base - 180,
    )

    root = tk.Tk()
    root.title("Demo Visualizador — Granularidad por Gráfica (Tarea #61)")
    root.geometry("1160x760")
    panel = PanelCuatroGraficasConGranularidad(root, df_demo)
    panel.pack(fill=tk.BOTH, expand=True)
    root.protocol("WM_DELETE_WINDOW", lambda: (panel.cerrar_figuras(), root.destroy()))
    root.mainloop()