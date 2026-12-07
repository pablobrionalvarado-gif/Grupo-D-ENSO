# Persistencia de modelos: pickle vs joblib

## Objetivo
Investigar cómo guardar y recuperar modelos predictivos entrenados en Python
(HU #3, tarea #32).

## pickle
- Módulo estándar de Python para serializar y deserializar objetos.
- Ventajas: sin dependencias externas; sirve para casi cualquier objeto.
- Desventajas: menos eficiente con arrays NumPy grandes.
- Extensión habitual: `.pkl`.

## joblib
- Librería optimizada para objetos con arrays NumPy grandes, como los
  modelos de scikit-learn.
- Ventajas: más eficiente con grandes volúmenes de datos, admite compresión
  (`compress=3`) y es la opción recomendada por scikit-learn.
- Desventajas: dependencia adicional.
- Extensión habitual: `.joblib`.

## Seguridad
Ambos formatos pueden ejecutar código arbitrario al cargar un archivo.
**No se deben cargar archivos de origen desconocido.**

## Comparativa

| | pickle | joblib |
|---|---|---|
| Origen | Biblioteca estándar | Librería externa |
| Arrays NumPy grandes | Menos eficiente | Más eficiente |
| Compresión | Manual | Integrada |
| Seguridad | Riesgo al cargar archivos no confiables | Igual |

## Conclusión
Usaremos **joblib** para guardar y cargar los modelos, porque los modelos de
scikit-learn contienen arrays NumPy y joblib los gestiona con mayor
eficiencia.