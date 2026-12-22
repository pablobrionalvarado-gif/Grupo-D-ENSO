"""Selector de modelo predictivo utilizando src/cargar_modelo.py (Tarea #58)."""

from __future__ import annotations

import inspect
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import src.cargar_modelo as mod_cargar_modelo

EXTENSIONES_MODELO = (".pkl", ".joblib", ".sav", ".model", ".json")


def listar_modelos_disponibles(directorio: str | Path = "models") -> list[Path]:
    """Devuelve la lista ordenada de ficheros de modelo presentes en el directorio."""
    carpeta = Path(directorio)
    if not carpeta.exists() or not carpeta.is_dir():
        return []
    return sorted(
        ruta
        for ruta in carpeta.iterdir()
        if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES_MODELO
    )


def _invocar_cargar_modelo(ruta: str | Path) -> Any:
    """Llama a la función de carga disponible en src/cargar_modelo.py."""
    candidatas = ("cargar_modelo", "load_model", "cargar_modelo_predictivo")
    for nombre in candidatas:
        fn = getattr(mod_cargar_modelo, nombre, None)
        if callable(fn):
            params = inspect.signature(fn).parameters
            if len(params) >= 1:
                return fn(str(ruta))
            return fn()
    raise RuntimeError(
        "No se encontró una función compatible (p. ej. cargar_modelo) en src/cargar_modelo.py."
    )


class PanelSelectorModelo(ttk.LabelFrame):
    """Panel Tkinter para listar, examinar y cargar un modelo predictivo guardado."""

    def __init__(
        self,
        parent: tk.Misc,
        directorio_modelos: str | Path = "models",
        on_modelo_cargado: Callable[[Any, Path], None] | None = None,
    ) -> None:
        super().__init__(
            parent,
            text="Selector de Modelo Predictivo",
            padding=12,
        )
        self.directorio_modelos = Path(directorio_modelos)
        self.on_modelo_cargado = on_modelo_cargado
        self.modelo_actual: Any = None
        self.ruta_modelo_actual: Path | None = None

        self.var_modelo = tk.StringVar()
        self.var_estado = tk.StringVar(value="Ningún modelo cargado.")

        self._construir_ui()
        self.actualizar_lista_modelos()

    def _construir_ui(self) -> None:
        fila_sel = ttk.Frame(self)
        fila_sel.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(fila_sel, text="Modelo disponible:").pack(side=tk.LEFT, padx=(0, 8))
        self.combo_modelos = ttk.Combobox(
            fila_sel,
            textvariable=self.var_modelo,
            state="readonly",
            width=46,
        )
        self.combo_modelos.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        ttk.Button(
            fila_sel, text="Actualizar", command=self.actualizar_lista_modelos
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(fila_sel, text="Examinar...", command=self._examinar_modelo).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(fila_sel, text="Cargar modelo", command=self._cargar_seleccionado).pack(
            side=tk.LEFT
        )

        ttk.Label(self, textvariable=self.var_estado, foreground="#1f4e78").pack(
            anchor=tk.W
        )

    def actualizar_lista_modelos(self) -> None:
        """Recarga la lista de modelos encontrados en la carpeta configurada."""
        modelos = listar_modelos_disponibles(self.directorio_modelos)
        rutas_str = [str(m) for m in modelos]
        self.combo_modelos["values"] = rutas_str

        if rutas_str:
            self.var_modelo.set(rutas_str[0])
            self.var_estado.set(
                f"{len(rutas_str)} modelo(s) encontrado(s) en '{self.directorio_modelos}'."
            )
        else:
            self.var_modelo.set("")
            self.var_estado.set(
                f"No se encontraron modelos en '{self.directorio_modelos}'. Usa 'Examinar...' para elegir uno."
            )

    def _examinar_modelo(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo de modelo predictivo",
            initialdir=str(self.directorio_modelos)
            if self.directorio_modelos.exists()
            else ".",
            filetypes=[
                ("Modelos guardados", "*.pkl *.joblib *.sav *.model *.json"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not ruta:
            return
        valores = list(self.combo_modelos["values"])
        if ruta not in valores:
            valores.append(ruta)
            self.combo_modelos["values"] = valores
        self.var_modelo.set(ruta)

    def _cargar_seleccionado(self) -> None:
        ruta_txt = self.var_modelo.get().strip()
        if not ruta_txt:
            messagebox.showwarning(
                "Sin modelo", "Selecciona primero un modelo predictivo de la lista."
            )
            return

        ruta = Path(ruta_txt)
        try:
            modelo = _invocar_cargar_modelo(ruta)
            self.modelo_actual = modelo
            self.ruta_modelo_actual = ruta
            self.var_estado.set(f"Modelo cargado: {ruta.name}")
            messagebox.showinfo(
                "Modelo cargado",
                f"El modelo '{ruta.name}' se ha cargado correctamente.",
            )
            if self.on_modelo_cargado is not None:
                self.on_modelo_cargado(modelo, ruta)
        except Exception as exc:
            self.var_estado.set("Error al cargar el modelo.")
            messagebox.showerror("Error de carga", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Visualizador — Selector de Modelo (Tarea #58)")
    root.geometry("780x170")
    panel = PanelSelectorModelo(root)
    panel.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
    root.mainloop()