# 1. CHESSCAR: Adivina tu carro en menos de lo que canta un gallo

**Proyecto integrador · Herramientas de Procesamiento para IA (IN1050)**  
**Grupo:** A1 · **Equipo:** 1

**CHESSCAR** es un sistema de corroboración visual anti-fraude diseñado para complementar los **arcos lectores de placas (LPR) y el control vehicular de tránsito**. A partir de una fotografía del automóvil, identifica su **marca, modelo y año (Top 3)** y lo compara contra el vehículo registrado para la placa detectada en el padrón; en caso de que el automóvil físico no coincida con el modelo asignado a esa placa (posible placa sobrepuesta o clonada), emite de inmediato una **señal preventiva a la unidad de tránsito más cercana** para su inspección física.

![Arquitectura operativa del sistema CHESSCAR](docs/img/flujo_chesscar.png)

## La app

* **Space en Hugging Face (ZeroGPU):** [https://huggingface.co/spaces/LegionAlloy390/in1050-a1-vehiculos](https://huggingface.co/spaces/LegionAlloy390/in1050-a1-vehiculos) *(reemplazar con la URL real del Space publicado)*

![Captura de la app CHESSCAR](docs/img/captura_app.png)

### Cómo correr la app en local

1. Clona el repositorio y entra a la carpeta del proyecto:
   ```bash
   git clone https://github.com/raulchessani-art/in1050-a1-vehiculos.git
   cd in1050-a1-vehiculos
   ```
2. Crea un entorno virtual y actívalo según tu sistema operativo:
   ```bash
   python -m venv .venv
   ```
   * **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   * **Windows (Git Bash):**
     ```bash
     source .venv/Scripts/activate
     ```
   * **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```
3. Instala las dependencias base del Space y agrega `gradio` y `spaces` (la receta `app/requirements.txt` omite `gradio` porque Hugging Face Spaces lo gestiona por separado):
   ```bash
   pip install -r app/requirements.txt
   pip install gradio spaces
   ```
4. Ejecuta la aplicación desde la carpeta `app/`:
   ```bash
   cd app
   python app.py
   ```
   *(También puedes iniciarla desde la raíz del repositorio con `python app/app.py`.)*

## 2. Equipo

| Nombre completo | Papel en el proyecto | Ficha individual |
| :--- | :--- | :--- |
| Raúl Chessani | Investigación de la problemática, caso de uso y gestión del repositorio | [Ver ficha](equipo/Chess.md) |
| Erik Aguirre | Búsqueda, evaluación comparativa del modelo de IA y análisis ético | [Ver ficha](equipo/erik.md) |
| Cristopher Cortés | Documentación técnica, clasificación del modelo y diseño de diagramas | [Ver ficha](equipo/Cristopher.md) |
| Daniel Juárez | Ingeniería de requerimientos, infraestructura e implementación del modelo | [Ver ficha](equipo/daniel.md) |

## 3. Problemática

En México circulan más de 58 millones de vehículos (INEGI) y se registran más de 100,000 robos vehiculares al año ante fiscalías (SESNSP), además de alrededor de 60,000 a 63,000 unidades aseguradas robadas al año con una tasa de recuperación cercana al 42–45 % según la AMIS. Una de las modalidades delictivas más frecuentes para evadir arcos lectores de placas y cámaras de vigilancia (C4/C5) es el uso de **placas sobrepuestas o clonadas**: si un vehículo robado porta placas limpias de otro automóvil, los lectores LPR tradicionales solo leen los caracteres alfanuméricos sin detectar que la carrocería física no corresponde al modelo ni al propietario del padrón. Para consultar el análisis detallado, cifras oficiales y alternativas evaluadas, revisa nuestra [investigación completa de la problemática](docs/investigacion.md).

## 4. Caso de uso

* **Usuario:** Operadores de centros de monitoreo vial (C4/C5), autoridades de tránsito y sistemas de arcos lectores de placas (LPR).
* **Entrada (qué le da al sistema):** Una fotografía clara del vehículo (JPG o PNG) junto con la **placa detectada** por el lector de matrículas (que consulta el modelo, año y propietario en el padrón vehicular).
* **Salida (qué recibe de vuelta):** El **Top 3 de predicciones** más probables de **marca, modelo y año** (`Make Model Year`) con su porcentaje de confianza (~50 % en Top-1 y ~75–80 % al considerar las opciones principales) y el **dictamen de corroboración**: coincidencia confirmada o **alerta preventiva enviada al tránsito más cercano** ante posible fraude por placa sobrepuesta.

## 5. Modelo

| Dato | Respuesta |
| :--- | :--- |
| **Identificador** | [`Jordo23/vehicle-classifier`](https://huggingface.co/Jordo23/vehicle-classifier) |
| **Tarea (pipeline tag)** | `image-classification` |
| **Número de parámetros** | $\approx 19\text{M}$ ($19,000,000$ parámetros · arquitectura base EfficientNet-B4 vía `timm`) |
| **Licencia** | `MIT` (MIT License - libre para uso personal y comercial) |
| **Limitación (copiada de la Model Card)** | *"Best performance on clear, well-lit photographs. May struggle with: Heavily occluded vehicles; Unusual angles (top-down, extreme close-ups); Very old/rare vehicles not in training data; Heavily modified or custom vehicles. Color detection is handled separately (not part of this model)."* <br><br>*(Traducción: Mejor desempeño en fotografías claras y bien iluminadas. Puede presentar dificultades con: vehículos fuertemente ocluidos, ángulos inusuales como tomas cenitales o primeros planos extremos, vehículos muy antiguos o raros ausentes en el conjunto de entrenamiento VMMRdb, y vehículos modificados o personalizados. La detección de color se maneja por separado).* |

## 6. Cómo funciona

```mermaid
flowchart LR
    A(["Foto del vehículo + placa leída"]) -->|imagen JPG o PNG| B{"¿Imagen clara y legible?"}
    B -->|No: oscura u ocluida| C["Marcar para revisión manual"]
    B -->|Sí: imagen válida| D[/"Preprocesamiento RGB 380x380"/]
    D -->|tensor normalizado| E[["Modelo: Jordo23/vehicle-classifier"]]
    E -->|Top 3 predicciones| F{"¿Coincide con el modelo de la placa?"}
    F -->|Sí: en Top 3| G(["Coincidencia confirmada"])
    F -->|No: discrepancia| H(["Alerta preventiva al tránsito cercano"])
```

## 7. Infraestructura

Tomando como referencia los aproximadamente $19,000,000$ de parámetros declarados en la [Model Card](https://huggingface.co/Jordo23/vehicle-classifier), la memoria estimada para almacenar únicamente los pesos en punto flotante de media precisión ($\text{FP16}$, $2\ \text{bytes}$ por parámetro) es:

$$
\text{Memoria de los pesos} = 19,000,000\ \text{parámetros} \times 2\ \text{bytes} = 38,000,000\ \text{bytes} \approx 38\ \text{MB}
$$

En precisión simple ($\text{FP32}$, $4\ \text{bytes}$ por parámetro), la misma estimación corresponde a aproximadamente $76\ \text{MB}$ para los pesos. Estas cifras no representan toda la RAM o VRAM necesaria para ejecutar el modelo: también se requiere memoria para las imágenes de entrada, las activaciones intermedias y el entorno de ejecución. El tamaño del checkpoint en disco es una medida distinta.

* **Dónde correrá el modelo:** En **Hugging Face Spaces con ZeroGPU** (despliegue público de `app/app.py` con Gradio y `@spaces.GPU`), además de soporte para ejecución en **Google Colab con GPU** y **nodo local de monitoreo vial** (CPU o GPU con PyTorch).
* **Por qué:** ZeroGPU asigna GPU bajo demanda únicamente durante la inferencia (`clasificar`), manteniendo el modelo en CPU al iniciar y permitiendo ejecutar el prototipo en internet sin servidores dedicados de alto costo. En entorno local, Python, PyTorch, `transformers`, `gradio` y `spaces` facilitan pruebas reproducibles e integración con cámaras LPR.
* **Validación pendiente:** Documentar las mediciones de uso máximo de memoria y tiempo de inferencia bajo carga continua en ZeroGPU y en hardware local, especificando precisión y tamaño de lote. Los $38\ \text{MB}$ son una estimación de los pesos en FP16; todavía no se ha medido el consumo total en ejecución continua.

## 8. Riesgo ético

* **Riesgo principal:** **Privacidad del propietario, vigilancia masiva y falsos positivos por error del modelo.** Consultar el propietario a partir de una placa involucra datos personales sensibles (LFPDPPP). Además, dado que la exactitud Top-1 del modelo es de $\approx 50\%$ (y puede caer en vehículos subcompactos mexicanos no cubiertos en VMMRdb o en tomas nocturnas), una discrepancia automática podría generar falsas alertas contra conductores inocentes.
* **Mitigación:**
  1. En el prototipo académico (`app.py`), el padrón vehicular y los propietarios son **100 % ficticios/simulados**; en un despliegue real, el acceso al padrón debe quedar restringido estrictamente a autoridades de tránsito competentes y eliminando metadatos EXIF tras la consulta.
  2. Aplicar un **umbral mínimo de confianza** antes de emitir alertas y mantener **supervisión humana obligatoria (*human-in-the-loop*)**: la señal enviada al tránsito cercano es únicamente preventiva para verificar físicamente el NIV/VIN y la tarjeta de circulación, nunca para emitir multas ni detenciones automatizadas.

## 9. Cambios respecto a la Fase 1

A partir de la retroalimentación recibida en la Fase 1 y la definición final del caso de uso, realizamos los siguientes ajustes:
* **Enfoque en corroboración anti-fraude de placas (LPR + Visión Computacional):** Integramos la clasificación visual de **CHESSCAR** con un sistema lector de placas que consulta el modelo y propietario registrados en el padrón; si el automóvil físico no coincide con el Top 3 del modelo, se emite una señal preventiva al tránsito más cercano para atender posibles fraudes por **placas sobrepuestas**.
* **Corrección del cálculo matemático de memoria:** Se rectificó la fórmula en bloque LaTeX multiplicando los $19,000,000$ de parámetros por $2\ \text{bytes}$, obteniendo un valor realista de $38,000,000\ \text{bytes}$ ($\approx 38\ \text{MB}$) coherente con la arquitectura EfficientNet-B4.
* **Transcripción fiel de la limitación desde la Model Card:** Se incorporó textualmente el apartado *Limitations* publicado en la Model Card oficial de `Jordo23/vehicle-classifier` (iluminación, oclusión, ángulos inusuales, cobertura y ausencia de detección de color).
* **Alineación a salida Top 3 con umbral de confianza:** Ajustamos `app.py` para entregar las **3 etiquetas más probables** con su porcentaje, equilibrando cobertura y precisión para el cruce contra el padrón vehicular.

## 10. Siguientes pasos

Lista de tareas de consolidación para el **Parcial III**:

- [x] Implementar `app/app.py` con Gradio, `transformers` y `torch` cargando `Jordo23/vehicle-classifier` y la función `clasificar(imagen)` (Top 3).
- [x] Integrar el módulo de cruce automático **placa vs. Top 3** con padrón simulado, semáforo de alertas, bitácora de sesión y envío de alerta preventiva al tránsito cercano en `app/app.py`.
- [x] Adaptar `app/app.py` para **Hugging Face Spaces (ZeroGPU)** con `spaces`, `@spaces.GPU`, carga inicial en CPU y ejemplos interactivos en un clic (`app/ejemplos/`).
- [ ] Calibrar el umbral mínimo de confianza y validar latencia, memoria y tasa de acierto Top 3 en pruebas con fotografías reales en ZeroGPU y entorno local antes de la exposición final.

## 11. Referencias

1. **Jordo23.** (2024). *Vehicle Classifier - Dude, What's My Car? (Model Card)*. Hugging Face. [https://huggingface.co/Jordo23/vehicle-classifier](https://huggingface.co/Jordo23/vehicle-classifier)
2. **Tafazzoli, F., Frigui, H., & Nishiyama, K.** (2017). *A Large and Diverse Dataset for Improved Vehicle Make and Model Recognition (VMMRdb)*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops. [https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html)
3. **Instituto Nacional de Estadística y Geografía (INEGI).** (2025). *Parque Vehicular: Vehículos de motor registrados en circulación en México*. [https://www.inegi.org.mx/temas/vehiculos/](https://www.inegi.org.mx/temas/vehiculos/)
4. **Secretariado Ejecutivo del Sistema Nacional de Seguridad Pública (SESNSP).** (2025). *Incidencia delictiva y Registro Público Vehicular (REPUVE)*. Gobierno de México. [https://www.gob.mx/sesnsp](https://www.gob.mx/sesnsp)
5. **Asociación Mexicana de Instituciones de Seguros (AMIS).** (2025). *Centro Estadístico del Sector Asegurador: Reporte de robo y recuperación de vehículos*. [https://centroestadisticoamis.mx/](https://centroestadisticoamis.mx/)
6. **Universidad Iberoamericana León.** (2025). *Reflexionan en Ibero León sobre Inteligencia Artificial y Humanismo a partir de la encíclica Magnifica Humanitas*. [https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257](https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257)

