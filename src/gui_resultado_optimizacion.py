import importlib
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from src.optimizador import ResultadoOptimizacion


def _guardar_con_modulo_proyecto(modelo: Any, ruta: str) -> None:
    """Intenta usar src.guardar_modelo si expone una función conocida; si no, usa joblib/pickle."""
    modulo = importlib.import_module("src.guardar_modelo")
    for nombre in ("guardar_modelo", "save_model", "guardar"):
        fn = getattr(modulo, nombre, None)
        if callable(fn):
            try:
                fn(modelo, ruta)
                return
            except TypeError:
                fn(ruta, modelo)
                return

    try:
        import joblib  # type: ignore

        joblib.dump(modelo, ruta)
    except ImportError:
        import pickle

        with open(ruta, "wb") as f:
            pickle.dump(modelo, f)


class PanelResultadoOptimizacion(ttk.LabelFrame):
    def __init__(
        self,
        parent: tk.Misc,
        paso_temporal: str = "no especificado",
        variable_observada: str = "demanda_real",
        nombre_metodo: str = "modelo_optimizado",
    ) -> None:
        super().__init__(parent, text="Resultado de optimización (HU #6 - #82)", padding=10)
        self.paso_temporal = paso_temporal
        self.variable_observada = variable_observada
        self.nombre_metodo = nombre_metodo
        self.resultado_actual: ResultadoOptimizacion | None = None

        self._construir_widgets()
        self.set_resultado(None)

    def _construir_widgets(self) -> None:
        self.texto_resumen = tk.Text(self, height=10, width=72, state="disabled", wrap="word")
        self.texto_resumen.pack(fill="both", expand=True, pady=(0, 8))

        acciones = ttk.Frame(self)
        acciones.pack(fill="x")

        self.btn_guardar = ttk.Button(
            acciones,
            text="Guardar modelo optimizado...",
            command=self.guardar_modelo_optimizado,
            state="disabled",
        )
        self.btn_guardar.pack(side="left")

        self.lbl_guardado = ttk.Label(acciones, text="Sin guardar")
        self.lbl_guardado.pack(side="left", padx=(10, 0))

    def set_metadata(
        self,
        paso_temporal: str | None = None,
        variable_observada: str | None = None,
        nombre_metodo: str | None = None,
    ) -> None:
        if paso_temporal is not None:
            self.paso_temporal = paso_temporal
        if variable_observada is not None:
            self.variable_observada = variable_observada
        if nombre_metodo is not None:
            self.nombre_metodo = nombre_metodo
        if self.resultado_actual is not None:
            self.set_resultado(self.resultado_actual)

    def set_resultado(self, resultado: ResultadoOptimizacion | None) -> None:
        self.resultado_actual = resultado
        self.texto_resumen.configure(state="normal")
        self.texto_resumen.delete("1.0", "end")

        if resultado is None:
            self.texto_resumen.insert("end", "Aún no se ha ejecutado ninguna optimización.")
            self.texto_resumen.configure(state="disabled")
            self.btn_guardar.configure(state="disabled")
            self.lbl_guardado.configure(text="Sin guardar")
            return

        lineas = [
            "=== DESCRIPCIÓN DEL MODELO ===",
            f"Paso temporal: {self.paso_temporal}",
            f"Variable observada: {self.variable_observada}",
            "",
            "=== MÉTODO E HIPERPARÁMETROS ===",
            f"Método predictivo: {self.nombre_metodo}",
            f"Hiperparámetros optimizados: {resultado.mejores_params_globales}",
            f"Métrica general (test por incremento): {resultado.metrica_general:.6f}",
            f"Incrementos evaluados: {len(resultado.ventanas)}",
        ]
        self.texto_resumen.insert("end", "\n".join(lineas))
        self.texto_resumen.configure(state="disabled")

        tiene_modelo = resultado.modelo_optimizado is not None
        self.btn_guardar.configure(state="normal" if tiene_modelo else "disabled")
        self.lbl_guardado.configure(text="Listo para guardar")

    def guardar_modelo_optimizado(self) -> str | None:
        if self.resultado_actual is None or self.resultado_actual.modelo_optimizado is None:
            messagebox.showwarning("Sin modelo", "No hay un modelo optimizado para guardar.")
            return None

        ruta = filedialog.asksaveasfilename(
            title="Guardar modelo optimizado",
            defaultextension=".joblib",
            initialfile="modelo_optimizado.joblib",
            filetypes=[
                ("Modelo Joblib", "*.joblib"),
                ("Modelo Pickle", "*.pkl"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not ruta:
            return None

        try:
            _guardar_con_modulo_proyecto(self.resultado_actual.modelo_optimizado, ruta)
        except Exception as exc:
            messagebox.showerror("Error al guardar", f"No se pudo guardar el modelo:\n{exc}")
            return None

        nombre_archivo = Path(ruta).name
        self.lbl_guardado.configure(text=f"Guardado: {nombre_archivo}")
        messagebox.showinfo("Guardado correcto", f"Modelo optimizado guardado en:\n{ruta}")
        return ruta


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Resultado de Optimización — REE / MLSoft")
    root.geometry("620x300")

    panel = PanelResultadoOptimizacion(
        root,
        paso_temporal="1 hora",
        variable_observada="demanda_real",
        nombre_metodo="Ridge Regression",
    )
    panel.pack(fill="both", expand=True, padx=12, pady=12)

    resultado_demo = SimpleNamespace(
        mejores_params_globales={"alpha": 1.0, "fit_intercept": True},
        metrica_general=0.014250,
        ventanas=[None] * 6,
        modelo_optimizado={"metodo": "Ridge", "alpha": 1.0},
    )
    panel.set_resultado(resultado_demo)  # type: ignore[arg-type]

    root.mainloop()