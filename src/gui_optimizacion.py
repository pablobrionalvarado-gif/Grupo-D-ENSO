from dataclasses import dataclass
from typing import Any
import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd

from src.optimizador import generar_ventanas_incrementales


@dataclass
class ResumenVentanas:
    total_incrementos: int
    filas_por_incremento: list[tuple[int, int, int, int]]  # (idx, train, val, test)


def calcular_resumen_ventanas(
    df: pd.DataFrame | None,
    n_train_inicial: int,
    n_val: int,
    n_test: int,
    paso: int | None = None,
) -> ResumenVentanas:
    if df is None or df.empty:
        raise ValueError("No hay datos cargados o preprocesados para calcular las ventanas.")

    ventanas = generar_ventanas_incrementales(
        df=df,
        n_train_inicial=n_train_inicial,
        n_val=n_val,
        n_test=n_test,
        paso=paso,
    )
    filas = [
        (idx, len(tr), len(va), len(te))
        for idx, (tr, va, te) in enumerate(ventanas, start=1)
    ]
    return ResumenVentanas(total_incrementos=len(filas), filas_por_incremento=filas)


class PanelOptimizacion(ttk.LabelFrame):
    def __init__(self, parent: tk.Misc, on_optimizar: Any = None) -> None:
        super().__init__(parent, text="Optimización de modelos (HU #6)", padding=10)
        self.on_optimizar = on_optimizar
        self.modelo_disponible: Any = None
        self.df_datos: pd.DataFrame | None = None
        self.ultimo_resumen: ResumenVentanas | None = None

        self._construir_widgets()
        self.set_modelo_disponible(None)

    def _construir_widgets(self) -> None:
        grid = ttk.Frame(self)
        grid.pack(fill="x", pady=(0, 8))

        self.var_train = tk.StringVar(value="720")
        self.var_val = tk.StringVar(value="168")
        self.var_test = tk.StringVar(value="168")
        self.var_paso = tk.StringVar(value="168")

        campos = [
            ("Ventana train inicial (filas):", self.var_train),
            ("Ventana validación (filas):", self.var_val),
            ("Ventana test (filas):", self.var_test),
            ("Avance / paso (filas):", self.var_paso),
        ]
        self._entradas: list[ttk.Entry] = []
        for fila, (etiqueta, var) in enumerate(campos):
            ttk.Label(grid, text=etiqueta).grid(row=fila, column=0, sticky="w", padx=(0, 8), pady=2)
            entrada = ttk.Entry(grid, textvariable=var, width=12)
            entrada.grid(row=fila, column=1, sticky="w", pady=2)
            self._entradas.append(entrada)

        botones = ttk.Frame(self)
        botones.pack(fill="x", pady=(0, 8))

        self.btn_calcular = ttk.Button(
            botones, text="Calcular incrementos", command=self.calcular_ventanas
        )
        self.btn_calcular.pack(side="left", padx=(0, 6))

        self.btn_optimizar = ttk.Button(
            botones, text="Ejecutar optimización", command=self._ejecutar_optimizar
        )
        self.btn_optimizar.pack(side="left")

        self.lbl_estado = ttk.Label(self, text="Estado: sin modelo disponible.")
        self.lbl_estado.pack(anchor="w", pady=(0, 4))

        self.lbl_resumen = ttk.Label(self, text="Incrementos: 0")
        self.lbl_resumen.pack(anchor="w", pady=(0, 4))

        self.tabla = ttk.Treeview(
            self, columns=("inc", "train", "val", "test"), show="headings", height=6
        )
        for col, texto in [("inc", "Inc."), ("train", "Train"), ("val", "Val"), ("test", "Test")]:
            self.tabla.heading(col, text=texto)
            self.tabla.column(col, width=75, anchor="center")
        self.tabla.pack(fill="both", expand=True)

    def set_datos(self, df: pd.DataFrame | None) -> None:
        self.df_datos = df

    def set_modelo_disponible(self, modelo: Any) -> None:
        self.modelo_disponible = modelo
        activo = modelo is not None
        estado_widget = "normal" if activo else "disabled"

        for entrada in self._entradas:
            entrada.configure(state=estado_widget)
        self.btn_calcular.configure(state=estado_widget)
        self.btn_optimizar.configure(state=estado_widget)

        if activo:
            self.lbl_estado.configure(text="Estado: modelo disponible. Optimización habilitada.")
        else:
            self.lbl_estado.configure(text="Estado: deshabilitada (crea o carga un modelo primero).")
            self._limpiar_tabla()

    def _limpiar_tabla(self) -> None:
        for item in self.tabla.get_children():
            self.tabla.delete(item)
        self.lbl_resumen.configure(text="Incrementos: 0")
        self.ultimo_resumen = None

    def _leer_entero(self, var: tk.StringVar, nombre: str) -> int:
        try:
            valor = int(var.get().strip())
        except ValueError as exc:
            raise ValueError(f"'{nombre}' debe ser un número entero válido.") from exc
        if valor <= 0:
            raise ValueError(f"'{nombre}' debe ser mayor que 0.")
        return valor

    def calcular_ventanas(self) -> ResumenVentanas | None:
        if self.modelo_disponible is None:
            messagebox.showwarning("Sin modelo", "Debes crear o cargar un modelo antes de optimizar.")
            return None
        try:
            n_train = self._leer_entero(self.var_train, "Ventana train inicial")
            n_val = self._leer_entero(self.var_val, "Ventana validación")
            n_test = self._leer_entero(self.var_test, "Ventana test")
            paso = self._leer_entero(self.var_paso, "Avance / paso")
            resumen = calcular_resumen_ventanas(self.df_datos, n_train, n_val, n_test, paso)
        except ValueError as exc:
            self._limpiar_tabla()
            messagebox.showerror("Error en separación", str(exc))
            return None

        self._limpiar_tabla()
        self.ultimo_resumen = resumen
        self.lbl_resumen.configure(text=f"Incrementos totales: {resumen.total_incrementos}")
        for idx, tr, va, te in resumen.filas_por_incremento:
            self.tabla.insert("", "end", values=(idx, tr, va, te))
        return resumen

    def _ejecutar_optimizar(self) -> None:
        resumen = self.calcular_ventanas()
        if resumen is None:
            return
        if callable(self.on_optimizar):
            self.on_optimizar(resumen)


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Optimizador de Modelos Predictivos — REE / MLSoft")
    root.geometry("540x380")

    def _aviso_optimizacion(resumen: ResumenVentanas) -> None:
        messagebox.showinfo(
            "Optimización iniciada",
            f"Optimización ejecutada sobre {resumen.total_incrementos} incrementos.",
        )

    panel = PanelOptimizacion(root, on_optimizar=_aviso_optimizacion)
    panel.pack(fill="both", expand=True, padx=12, pady=12)

    # Datos de ejemplo (2.000 horas) para visualizar los incrementos
    fechas = pd.date_range("2026-01-01", periods=2000, freq="h")
    df_demo = pd.DataFrame({"demanda_real": 25000.0}, index=fechas)
    panel.set_datos(df_demo)
    panel.set_modelo_disponible({"modelo": "Ridge"})
    panel.calcular_ventanas()

    root.mainloop()