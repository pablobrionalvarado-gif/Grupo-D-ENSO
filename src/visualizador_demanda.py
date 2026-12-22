"""Módulo de visualización de curvas de demanda eléctrica (Tarea #60)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def construir_dataframe_demanda(
    fechas: Iterable,
    demanda_real: Iterable[float],
    demanda_programada: Iterable[float],
    demanda_prevista: Iterable[float],
) -> pd.DataFrame:
    """Normaliza las tres series de demanda en un DataFrame indexado por fecha."""
    df = pd.DataFrame(
        {
            "fecha": pd.to_datetime(list(fechas)),
            "demanda_real": list(demanda_real),
            "demanda_programada": list(demanda_programada),
            "demanda_prevista": list(demanda_prevista),
        }
    )
    if df.empty:
        raise ValueError("No hay datos para representar las curvas de demanda.")
    return df.sort_values("fecha").reset_index(drop=True)


def crear_figuras_cuatro_graficas(
    df: pd.DataFrame,
    figsize: tuple[float, float] = (5.0, 3.0),
) -> dict[str, Figure]:
    """Genera las 4 figuras requeridas: real, programada, prevista y superpuesta."""
    fechas = df["fecha"]

    config_individuales = [
        ("real", "Demanda Real Instantánea", df["demanda_real"], "#1f77b4"),
        ("programada", "Demanda Programada", df["demanda_programada"], "#ff7f0e"),
        ("prevista", "Demanda Prevista (Modelo)", df["demanda_prevista"], "#2ca02c"),
    ]

    figuras: dict[str, Figure] = {}
    for clave, titulo, serie, color in config_individuales:
        fig = Figure(figsize=figsize, dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(fechas, serie, color=color, linewidth=1.6, label=titulo)
        ax.set_title(titulo, fontsize=10, fontweight="bold")
        ax.set_xlabel("Tiempo", fontsize=8)
        ax.set_ylabel("Demanda (MW)", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        figuras[clave] = fig

    # Cuarta gráfica: las tres curvas superpuestas
    fig_comp = Figure(figsize=figsize, dpi=100)
    ax_comp = fig_comp.add_subplot(111)
    ax_comp.plot(fechas, df["demanda_real"], color="#1f77b4", linewidth=1.6, label="Real")
    ax_comp.plot(
        fechas,
        df["demanda_programada"],
        color="#ff7f0e",
        linewidth=1.6,
        linestyle="--",
        label="Programada",
    )
    ax_comp.plot(
        fechas,
        df["demanda_prevista"],
        color="#2ca02c",
        linewidth=1.6,
        linestyle="-.",
        label="Prevista",
    )
    ax_comp.set_title("Comparativa: Real vs Programada vs Prevista", fontsize=10, fontweight="bold")
    ax_comp.set_xlabel("Tiempo", fontsize=8)
    ax_comp.set_ylabel("Demanda (MW)", fontsize=8)
    ax_comp.grid(True, linestyle="--", alpha=0.4)
    ax_comp.legend(loc="best", fontsize=8)
    fig_comp.autofmt_xdate()
    fig_comp.tight_layout()
    figuras["superpuesta"] = fig_comp

    return figuras


class PanelCuatroGraficas(ttk.Frame):
    """Componente Tkinter que muestra las 4 gráficas en una cuadrícula 2x2."""

    def __init__(self, parent: tk.Misc, df: pd.DataFrame) -> None:
        super().__init__(parent)
        self.canvases: dict[str, FigureCanvasTkAgg] = {}
        self.figuras = crear_figuras_cuatro_graficas(df)

        posiciones = [
            ("real", 0, 0),
            ("programada", 0, 1),
            ("prevista", 1, 0),
            ("superpuesta", 1, 1),
        ]
        for clave, fila, columna in posiciones:
            canvas = FigureCanvasTkAgg(self.figuras[clave], master=self)
            canvas.draw()
            widget = canvas.get_tk_widget()
            widget.grid(row=fila, column=columna, sticky="nsew", padx=6, pady=6)
            self.canvases[clave] = canvas

        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

    def cerrar_figuras(self) -> None:
        """Libera la memoria de las figuras matplotlib al cerrar el panel."""
        for fig in self.figuras.values():
            plt.close(fig)


if __name__ == "__main__":
    # Demo rápida con datos sintéticos para verificar visualmente las 4 gráficas
    fechas_demo = pd.date_range("2026-01-01", periods=48, freq="h")
    base = 25000 + 2500 * pd.Series(range(48)).apply(lambda i: (i % 24 - 12) / 12)
    df_demo = construir_dataframe_demanda(
        fechas_demo,
        demanda_real=base,
        demanda_programada=base + 300,
        demanda_prevista=base - 180,
    )

    root = tk.Tk()
    root.title("Demo Visualizador — 4 Gráficas de Demanda (Tarea #60)")
    root.geometry("1120x720")
    panel = PanelCuatroGraficas(root, df_demo)
    panel.pack(fill=tk.BOTH, expand=True)
    root.protocol("WM_DELETE_WINDOW", lambda: (panel.cerrar_figuras(), root.destroy()))
    root.mainloop()