mkdir -p docs
cat << 'EOF' > docs/optimizacion_hiperparametros.md
# Ajuste de hiperparámetros en modelos predictivos (HU #6 - Tarea #76)

## 1. Importancia del ajuste de hiperparámetros
Los hiperparámetros controlan la capacidad de generalización, la estabilidad y el coste computacional de los modelos de regresión y series temporales. En predicción de demanda eléctrica (CECOEL), una mala elección provoca sobreajuste a picos puntuales o subajuste ante cambios estacionales y de tendencia.

## 2. Métodos estudiados

### Grid Search (búsqueda en rejilla)
- **Funcionamiento:** evalúa todas las combinaciones posibles de un conjunto discreto de valores predefinidos.
- **Ventajas:** exhaustivo y reproducible en espacios pequeños; fácil de auditar.
- **Desventajas:** explosión combinatoria al añadir parámetros; desperdicia cómputo en zonas irrelevantes.

### Random Search (búsqueda aleatoria)
- **Funcionamiento:** muestrea configuraciones de forma aleatoria (o según distribuciones) durante un presupuesto fijo de iteraciones.
- **Ventajas:** mucho más eficiente que Grid Search cuando solo unos pocos hiperparámetros son críticos; mejor cobertura del espacio con el mismo tiempo.
- **Desventajas:** no garantiza encontrar el óptimo exacto; requiere fijar semilla para reproducibilidad.

### Optimización Bayesiana
- **Funcionamiento:** construye un modelo sustituto de la función objetivo y usa una función de adquisición para decidir qué configuración probar a continuación.
- **Ventajas:** converge en menos evaluaciones cuando entrenar cada modelo es caro.
- **Desventajas:** mayor sobrecarga de implementación y configuración; sensible a ruido en métricas de validación.

## 3. Criterio aplicado al proyecto
- **Respeto cronológico:** toda búsqueda de hiperparámetros se apoya en ventanas temporales incrementales (train/validación/test), nunca en particiones aleatorias.
- **Selección práctica:** para el optimizador del proyecto se prioriza una rejilla acotada/aleatoria sobre el modelo disponible y la evaluación agregada en test por incremento.
EOF