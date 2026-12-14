"""Interfaz gráfica mínima de demostración con Tkinter (Tarea #64)."""

import tkinter as tk
from tkinter import ttk


class VentanaMinima(tk.Tk):
    """Ventana básica con título, cuadro de entrada y botón con mensaje dinámico."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Demo GUI Mínima - Previsión de Demanda")
        self.geometry("440x210")
        self.resizable(False, False)

        contenedor = ttk.Frame(self, padding=20)
        contenedor.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            contenedor,
            text="Introduce un identificador de operador o nota:",
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W, pady=(0, 6))

        self.entrada_texto = ttk.Entry(contenedor, width=42)
        self.entrada_texto.pack(fill=tk.X, pady=(0, 12))
        self.entrada_texto.focus()

        boton = ttk.Button(
            contenedor,
            text="Mostrar mensaje",
            command=self._on_mostrar_mensaje,
        )
        boton.pack(pady=(0, 12))

        self.etiqueta_resultado = ttk.Label(
            contenedor,
            text="Esperando entrada del usuario...",
            foreground="#1f4e78",
            font=("Segoe UI", 10, "bold"),
        )
        self.etiqueta_resultado.pack(anchor=tk.W)

    def _on_mostrar_mensaje(self) -> None:
        texto = self.entrada_texto.get().strip()
        if texto:
            self.etiqueta_resultado.config(
                text=f"Operador registrado: {texto}",
                foreground="#1b5e20",
            )
        else:
            self.etiqueta_resultado.config(
                text="Por favor, escribe algún texto antes de pulsar el botón.",
                foreground="#b71c1c",
            )


if __name__ == "__main__":
    app = VentanaMinima()
    app.mainloop()