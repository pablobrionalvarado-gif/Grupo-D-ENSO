"""Muestra por consola la información de un modelo cargado.

HU #3, tarea #37.
"""

CLAVES_OBLIGATORIAS = ("descripcion", "metodo", "metricas")


def validar_paquete(paquete) -> None:
    """Comprueba que el paquete cargado tiene la estructura esperada."""
    if not isinstance(paquete, dict):
        raise ValueError("El archivo no contiene un paquete de modelo válido")
    faltan = [c for c in CLAVES_OBLIGATORIAS if c not in paquete]
    if faltan:
        raise ValueError(f"Al paquete le faltan las claves: {', '.join(faltan)}")


def formatear_info_modelo(paquete: dict) -> str:
    """Devuelve el texto con la información del modelo."""
    validar_paquete(paquete)

    desc = paquete["descripcion"]
    metodo = paquete["metodo"]
    metricas = paquete["metricas"]

    lineas = [
        "=" * 40,
        "MODELO CARGADO",
        "=" * 40,
        "Descripción",
        f"  Paso temporal:      {desc.get('paso_temporal', 'No disponible')}",
        f"  Variable observada: {desc.get('variable', 'No disponible')}",
        "Método predictivo",
        f"  Nombre: {metodo.get('nombre', 'No disponible')}",
        "  Hiperparámetros:",
    ]

    hiperparametros = metodo.get("hiperparametros", {})
    if hiperparametros:
        for clave, valor in hiperparametros.items():
            lineas.append(f"    - {clave}: {valor}")
    else:
        lineas.append("    (ninguno)")

    lineas.append("Métricas")
    for nombre, valor in metricas.items():
        sufijo = " %" if nombre == "MAPE" else ""
        lineas.append(f"  {nombre}: {valor:.4f}{sufijo}")
    lineas.append("=" * 40)

    return "\n".join(lineas)


def mostrar_info_modelo(paquete: dict) -> None:
    """Imprime por consola la información del modelo."""
    print(formatear_info_modelo(paquete))