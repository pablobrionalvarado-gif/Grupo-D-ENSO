"""Componentes de mensajes claros y retroalimentación visual UX (Tarea #62)."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

ESTILOS_ESTADO: dict[str, dict[str, str]] = {
    "info": {"icono": "ℹ️", "bg": "#e8f4fd", "fg": "#0b5394", "borde": "#90caf9"},
    "exito": {"icono": "✅", "bg": "#e8f5e9", "fg": "#1b5e20", "borde": "#81c784"},
    "aviso": {"icono": "⚠️", "bg": "#fff8e1", "fg": "#795548", "borde": "#ffd54f"},
    "error": {"icono": "❌", "bg": "#ffebee", "fg": "#b71c1c", "borde": "#ef9a9a"},
    "cargando": {"icono": "⏳", "bg": "#f3e5f5", "fg": "#4a148c", "borde": "#ce93d8"},
}


class BarraEstadoUX(tk.Frame):
    """Banner visual reutilizable para informar al operador en cada paso del flujo."""

    def __init__(self, parent: tk.Misc, mensaje_inicial: str = "Listo para comenzar.") -> None:
        super().__init__(parent, bd=1, relief=tk.SOLID, padx=10, pady=6)
        self.var_texto = tk.StringVar(value=mensaje_inicial)
        self.lbl_icono = tk.Label(self, font=("Segoe UI", 10))
        self.lbl_icono.pack(side=tk.LEFT, padx=(0, 8))

        self.lbl_mensaje = tk.Label(
            self,
            textvariable=self.var_texto,
            font=("Segoe UI", 9, "bold"),
            anchor=tk.W,
            justify=tk.LEFT,
        )
        self.lbl_mensaje.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.progreso = ttk.Progressbar(self, mode="indeterminate", length=110)
        self.mostrar("info", mensaje_inicial)

    def mostrar(self, nivel: str, mensaje: str) -> None:
        """Actualiza color, icono, texto y barra de progreso según el nivel indicado."""
        estilo = ESTILOS_ESTADO.get(nivel, ESTILOS_ESTADO["info"])
        self.config(bg=estilo["bg"], highlightbackground=estilo["borde"], highlightthickness=1)
        self.lbl_icono.config(text=estilo["icono"], bg=estilo["bg"], fg=estilo["fg"])
        self.lbl_mensaje.config(bg=estilo["bg"], fg=estilo["fg"])
        self.var_texto.set(mensaje)

        if nivel == "cargando":
            self.progreso.pack(side=tk.RIGHT, padx=(8, 0))
            self.progreso.start(12)
        else:
            self.progreso.stop()
            self.progreso.pack_forget()

        self.update_idletasks()

    def info(self, mensaje: str) -> None:
        self.mostrar("info", mensaje)

    def exito(self, mensaje: str) -> None:
        self.mostrar("exito", mensaje)

    def aviso(self, mensaje: str) -> None:
        self.mostrar("aviso", mensaje)

    def error(self, mensaje: str) -> None:
        self.mostrar("error", mensaje)

    def cargando(self, mensaje: str) -> None:
        self.mostrar("cargando", mensaje)


def mostrar_exito(titulo: str, detalle: str) -> None:
    """Muestra un diálogo de confirmación claro para el usuario."""
    messagebox.showinfo(titulo, detalle)


def mostrar_aviso(titulo: str, detalle: str) -> None:
    """Muestra un diálogo de advertencia con una acción sugerida."""
    messagebox.showwarning(titulo, detalle)


def mostrar_error(titulo: str, detalle: str, sugerencia: str | None = None) -> None:
    """Muestra un diálogo de error legible incluyendo cómo resolverlo."""
    texto = detalle if not sugerencia else f"{detalle}\n\nSugerencia: {sugerencia}"
    messagebox.showerror(titulo, texto)


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Demo UX — Mensajes y Retroalimentación Visual (Tarea #62)")
    root.geometry("680x200")

    banner = BarraEstadoUX(root, "Selecciona un paso para probar la retroalimentación visual.")
    banner.pack(fill=tk.X, padx=14, pady=16)

    botones = ttk.Frame(root)
    botones.pack(pady=10)
    ttk.Button(
        botones, text="Info", command=lambda: banner.info("Cargue un CSV con demanda real y programada.")
    ).pack(side=tk.LEFT, padx=4)
    ttk.Button(
        botones, text="Cargando", command=lambda: banner.cargando("Generando curva prevista...")
    ).pack(side=tk.LEFT, padx=4)
    ttk.Button(
        botones, text="Éxito", command=lambda: banner.exito("Gráficas actualizadas correctamente.")
    ).pack(side=tk.LEFT, padx=4)
    ttk.Button(
        botones, text="Aviso", command=lambda: banner.aviso("Falta seleccionar un modelo predictivo.")
    ).pack(side=tk.LEFT, padx=4)
    ttk.Button(
        botones, text="Error", command=lambda: banner.error("El archivo CSV no contiene la columna 'fecha'.")
    ).pack(side=tk.LEFT, padx=4)

    root.mainloop()