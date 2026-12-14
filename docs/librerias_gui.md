# Estudio Comparativo de Librerías GUI en Python (Tarea #63)

## 1. Objetivo
Evaluar las principales librerías disponibles en Python para el desarrollo de interfaces gráficas de escritorio (GUI), analizando sus ventajas, inconvenientes y adecuación al sistema privado «llave en mano» de previsión de demanda eléctrica.

---

## 2. Comparativa de Alternativas Analizadas

| Librería | Licencia / Instalación | Ventajas | Desventajas |
| :--- | :--- | :--- | :--- |
| **Tkinter** | Incluida en la librería estándar de Python (licencia PSF). | - Cero instalación externa (`import tkinter`), garantizando portabilidad inmediata.<br>- Curva de aprendizaje muy rápida y código ligero.<br>- Integración nativa con `matplotlib` (`FigureCanvasTkAgg`) para representar curvas de demanda. | - Estética más clásica/sobria frente a frameworks modernos (mejorable con `tkinter.ttk`).<br>- Menos widgets avanzados nativos (tablas complejas requieren `Treeview`). |
| **PyQt / PySide** | GPLv3 / Comercial (PyQt) o LGPL (PySide6). Requiere `pip install`. | - Aspecto visual profesional y nativo muy completo.<br>- Herramienta visual *Qt Designer* y gran variedad de componentes. | - Dependencia pesada (~100+ MB) que complica el entorno y CI.<br>- Curva de aprendizaje alta (signals/slots) y restricciones de licencia comercial en PyQt. |
| **Kivy** | MIT. Requiere `pip install kivy`. | - Multiplataforma real (incluye móviles Android/iOS y pantallas táctiles).<br>- Aceleración gráfica OpenGL. | - No utiliza controles nativos de escritorio (aspecto no estándar en PC).<br>- Mayor complejidad de empaquetado y consumo de recursos. |
| **wxPython** | wxWindows (LGPL). Requiere `pip install wxPython`. | - Widgets 100 % nativos del sistema operativo anfitrión.<br>- Buen rendimiento en aplicaciones de escritorio tradicionales. | - Compilación/instalación binaria a veces problemática según versión de Python y SO.<br>- Documentación más dispersa que Tkinter o Qt. |
| **Dear PyGui** | MIT. Requiere `pip install dearpygui`. | - Muy rápida (renderizado en GPU) y orientada a herramientas científicas/datos.<br>- Gráficas interactivas integradas. | - Paradigma *immediate-mode* distinto al estándar de eventos.<br>- Requiere soporte OpenGL/DirectX moderno (puede fallar en entornos virtuales o sin GPU). |
| **PySimpleGUI** | Comercial / Registro obligatorio en versiones recientes. | - Sintaxis muy corta para prototipos rápidos. | - Cambio de modelo de licencia reciente (exige clave/registro de usuario), lo que compromete la entrega «llave en mano» sin dependencias externas. |

---

## 3. Decisión Técnica Seleccionada: Tkinter (`tkinter` + `ttk`)
Se selecciona **Tkinter** (junto con el módulo temático `tkinter.ttk` y `matplotlib`) por los siguientes motivos:
1. **Entrega «llave en mano» sin dependencias de terceros:** Al formar parte de la biblioteca estándar de Python, no requiere licencias comerciales ni instalaciones pesadas adicionales.
2. **Compatibilidad total con el ecosistema del proyecto:** Convive sin conflictos con `pandas`, `scikit-learn`, `statsmodels` y `joblib`, permitiendo incrustar directamente gráficos de `matplotlib` para visualizar la demanda real frente a la predicha.
3. **Mantenibilidad:** Su arquitectura basada en eventos y frames modulares facilita que todo el equipo pueda ampliar las vistas de entrenamiento, evaluación y consulta de metadatos.