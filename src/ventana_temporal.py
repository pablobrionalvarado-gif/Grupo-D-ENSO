"""Creación de la ventana temporal a partir de un DataFrame CSV (Tarea #57)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class VentanaTemporal:
    """Representa el rango y la serie ordenada de pasos temporales del CSV."""

    columna_fecha: str
    inicio: pd.Timestamp
    fin: pd.Timestamp
    pasos: pd.DatetimeIndex
    frecuencia_estimada: str | None

    @property
    def num_pasos(self) -> int:
        return len(self.pasos)


def _detectar_columna_fecha(df: pd.DataFrame) -> str:
    """Localiza la columna de fecha/hora en el DataFrame."""
    candidatas = ("fecha", "timestamp", "datetime", "date", "time", "hora")
    for col in df.columns:
        if str(col).strip().lower() in candidatas:
            return str(col)

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return str(col)

    raise ValueError(
        "No se encontró una columna temporal en el CSV "
        "(por ejemplo: 'fecha', 'timestamp' o 'datetime')."
    )


def crear_ventana_temporal(
    df: pd.DataFrame,
    columna_fecha: str | None = None,
    fecha_inicio: str | pd.Timestamp | None = None,
    fecha_fin: str | pd.Timestamp | None = None,
) -> tuple[VentanaTemporal, pd.DataFrame]:
    """Construye la ventana temporal ordenada y filtra el DataFrame si se dan límites."""
    if df is None or df.empty:
        raise ValueError("El DataFrame está vacío; no se puede crear la ventana temporal.")

    col = columna_fecha or _detectar_columna_fecha(df)
    if col not in df.columns:
        raise ValueError(f"La columna temporal '{col}' no existe en el CSV.")

    df_out = df.copy()
    df_out[col] = pd.to_datetime(df_out[col], errors="raise")
    df_out = df_out.sort_values(col).drop_duplicates(subset=[col]).reset_index(drop=True)

    if fecha_inicio is not None:
        df_out = df_out[df_out[col] >= pd.to_datetime(fecha_inicio)]
    if fecha_fin is not None:
        df_out = df_out[df_out[col] <= pd.to_datetime(fecha_fin)]

    if df_out.empty:
        raise ValueError("El rango temporal seleccionado no contiene registros.")

    pasos = pd.DatetimeIndex(df_out[col])
    freq = pd.infer_freq(pasos) if len(pasos) >= 3 else None

    ventana = VentanaTemporal(
        columna_fecha=col,
        inicio=pasos[0],
        fin=pasos[-1],
        pasos=pasos,
        frecuencia_estimada=freq,
    )
    return ventana, df_out.reset_index(drop=True)


if __name__ == "__main__":
    # Prueba rápida con datos sintéticos
    df_demo = pd.DataFrame(
        {
            "fecha": pd.date_range("2026-01-01", periods=24, freq="h"),
            "demanda_real": [25000 + i * 50 for i in range(24)],
            "demanda_programada": [25100 + i * 45 for i in range(24)],
        }
    )
    ventana, _ = crear_ventana_temporal(df_demo)
    print(f"Columna: {ventana.columna_fecha}")
    print(f"Inicio:  {ventana.inicio}")
    print(f"Fin:     {ventana.fin}")
    print(f"Pasos:   {ventana.num_pasos} (freq={ventana.frecuencia_estimada})")