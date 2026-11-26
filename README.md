# 1. CHESSCAR: Adivina tu carro en menos de lo que canta un gallo

**Proyecto integrador · Herramientas de Procesamiento para IA (IN1050)**  
**Grupo:** A1 · **Equipo:** 1

**CHESSCAR** es un asistente visual inteligente ("Shazam" de autopartes) diseñado para el mercado de **refacciones usadas, deshuesaderos (yonkes), talleres mecánicos y compradores particulares**. Resuelve la necesidad operativa de identificar al instante la **marca, el modelo y el año** de un vehículo a partir de una fotografía tomada en un deshuesadero, taller o vía pública, permitiendo consultar **qué refacciones comparte con otros años o versiones** y generar enlaces directos de cotización (en Mercado Libre o inventarios de desguaces locales), eliminando errores de compatibilidad y horas perdidas respondiendo fotos por WhatsApp.

![Arquitectura operativa del sistema CHESSCAR](docs/img/flujo_chesscar.png)

## 2. Equipo

| Nombre completo | Papel en el proyecto | Ficha individual |
| :--- | :--- | :--- |
| Raúl Chessani | Investigación de la problemática, caso de uso y gestión del repositorio | [Ver ficha](equipo/Chess.md) |
| Erik Aguirre | Búsqueda, evaluación comparativa del modelo de IA y análisis ético | [Ver ficha](equipo/erik.md) |
| Cristopher Cortés | Documentación técnica, clasificación del modelo y diseño de diagramas | [Ver ficha](equipo/Cristopher.md) |
| Daniel Juárez | Ingeniería de requerimientos, infraestructura e implementación del modelo | [Ver ficha](equipo/daniel.md) |

## 3. Problemática

En México circulan más de 58 millones de vehículos con una edad promedio de 16.2 años (INEGI) dentro de un mercado *aftermarket* que supera los 47,600 millones de dólares anuales según la Industria Nacional de Autopartes (INA). En este ecosistema, cuando un conductor sufre un percance o requiere una pieza de colisión o desgaste (faros, salpicaderas, parrillas, retrovisores), los dueños de deshuesaderos, refaccionarias y talleres reciben cientos de fotografías diarias por WhatsApp preguntando *"¿le queda a mi carro?"* o *"¿qué carro es este para desarmarlo?"*; confundir dos años-modelo consecutivos provoca envíos equivocados, pérdidas económicas y devoluciones constantes. Para consultar el análisis detallado, cifras oficiales y alternativas evaluadas, revisa nuestra [investigación completa de la problemática](docs/investigacion.md).

## 4. Caso de uso

* **Usuario:** Dueños y vendedores de deshuesaderos (yonkes), refaccionarias, talleres de mecánica y hojalatería, y compradores particulares de autopartes en Marketplace.
* **Entrada (qué le da al sistema):** Una fotografía clara del vehículo (archivo de imagen en formato JPG o PNG) tomada en el yonke, taller o calle.
* **Salida (qué recibe de vuelta):** Un reporte en texto estructurado con el **Top 5 de predicciones** más probables de **marca, modelo y año** del automóvil (`Make Model Year`) acompañado de su porcentaje de confianza, sirviendo como base para identificar compatibilidad de refacciones y dirigir a enlaces de cotización (Mercado Libre o desguaces locales).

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
    A(["Fotografía del vehículo"]) -->|imagen JPG o PNG| B{"¿Imagen clara y bien iluminada?"}
    B -->|No: toma oscura u ocluida| C["Solicitar otra fotografía al usuario"]
    C -->|nueva captura| A
    B -->|Sí: imagen válida| D[/"Preprocesamiento RGB 380x380"/]
    D -->|tensor normalizado| E[["Modelo: Jordo23/vehicle-classifier"]]
    E -->|clasificación en 8,949 clases| F(["Salida: Top 5 (marca, modelo y año) para compatibilidad y cotización"])
```

## 7. Infraestructura

Tomando como referencia los aproximadamente $19,000,000$ de parámetros declarados en la [Model Card](https://huggingface.co/Jordo23/vehicle-classifier), la memoria estimada para almacenar únicamente los pesos en punto flotante de media precisión ($\text{FP16}$, $2\ \text{bytes}$ por parámetro) es:

$$
\text{Memoria de los pesos} = 19,000,000\ \text{parámetros} \times 2\ \text{bytes} = 38,000,000\ \text{bytes} \approx 38\ \text{MB}
$$

En precisión simple ($\text{FP32}$, $4\ \text{bytes}$ por parámetro), la misma estimación corresponde a aproximadamente $76\ \text{MB}$ para los pesos. Estas cifras no representan toda la RAM o VRAM necesaria para ejecutar el modelo: también se requiere memoria para las imágenes de entrada, las activaciones intermedias y el entorno de ejecución. El tamaño del checkpoint en disco es una medida distinta.

* **Dónde correrá el modelo:** Se propone Google Colab con GPU para el prototipo académico.
* **Por qué:** Permite trabajar en un cuaderno compartido con Python, PyTorch, `timm` y `huggingface_hub`, sin exigir una GPU dedicada en las computadoras del equipo ni en los talleres, refaccionarias y deshuesaderos. Antes de evaluar el prototipo, se registrarán el acelerador y los recursos de la sesión.
* **Validación pendiente:** En el Parcial III se medirá el uso máximo de memoria y el tiempo de inferencia, documentando el hardware, la precisión utilizada y el tamaño del lote. Los $38\ \text{MB}$ son una estimación de los pesos en FP16; todavía no se ha medido el consumo total ni la velocidad del prototipo.

## 8. Riesgo ético

* **Riesgo principal:** **Facilitación involuntaria del mercado ilícito de autopartes y sesgo de cobertura.** Por un lado, una herramienta rápida de identificación de piezas por fotografía podría ser utilizada indebidamente para agilizar el desmantelamiento y venta de partes de vehículos robados (o integrarse con cámaras para vigilancia masiva sin consentimiento). Por otro lado, al estar entrenado con el dataset estadounidense VMMRdb, podría presentar menor exactitud en vehículos subcompactos muy populares en México o autos chocados en deshuesaderos, generando compras de refacciones incompatibles.
* **Mitigación:**
  1. Enfocar el servicio exclusivamente a deshuesaderos, refaccionarias y talleres formalmente establecidos (recomendando el cruce de procedencia legal ante REPUVE), eliminar metadatos EXIF de geolocalización de las fotografías y descartar la imagen tras la consulta.
  2. Mantener un esquema de supervisión humana (*human-in-the-loop*) entregando el **Top 5 de predicciones** con su porcentaje de probabilidad en lugar de una compra automática, de modo que el vendedor o mecánico confirme físicamente la compatibilidad de la refacción antes de cerrar la venta.

## 9. Cambios respecto a la Fase 1

A partir de la retroalimentación recibida en la Fase 1 y la validación de viabilidad comercial del proyecto, realizamos los siguientes ajustes:
* **Pivote estratégico del caso de uso (de aseguradoras a refacciones y deshuesaderos):** Al analizar el mercado real, identificamos que las aseguradoras ya resuelven la identificación mediante el número de serie (VIN) en la tarjeta de circulación; en cambio, en el mercado de **autopartes usadas, yonkes y Marketplace**, compradores y vendedores operan directamente con fotografías sin acceso al VIN. Redirigimos el proyecto hacia este nicho de alto volumen manteniendo intacta la arquitectura técnica.
* **Corrección del cálculo matemático de memoria:** Se rectificó la fórmula en bloque LaTeX multiplicando los $19,000,000$ de parámetros por $2\ \text{bytes}$, obteniendo un valor realista de $38,000,000\ \text{bytes}$ ($\approx 38\ \text{MB}$) coherente con la arquitectura EfficientNet-B4 y justificando con precisión la elección de Google Colab con GPU.
* **Transcripción fiel de la limitación desde la Model Card:** Se incorporó textualmente el apartado *Limitations* publicado en la Model Card oficial de `Jordo23/vehicle-classifier` (condiciones de iluminación, oclusión, ángulos inusuales, cobertura de modelos raros/modificados y ausencia de detección de color).
* **Alineación de la salida Top-5:** Se enfocó la salida del sistema en el **Top 5 de predicciones** de marca, modelo y año (aprovechando la exactitud Top-5 de $75\text{--}80\%$ frente al $\approx 50\%$ de Top-1 en las $8,949$ clases) para acelerar la búsqueda de compatibilidad y cotización de piezas.

## 10. Siguientes pasos

Lista de tareas que el equipo desarrollará durante el **Parcial III**:

- [ ] Configurar el cuaderno base en Google Colab con soporte de GPU e instalar las dependencias (`timm`, `torch`, `torchvision`, `huggingface_hub`, `Pillow` y `gradio`).
- [ ] Implementar el módulo de descarga automática de pesos (`vehicle_classifier.pth` y `class_mapping.csv`) desde el repositorio [`Jordo23/vehicle-classifier`](https://huggingface.co/Jordo23/vehicle-classifier).
- [ ] Desarrollar el pipeline de preprocesamiento de imágenes (conversión a RGB, redimensionamiento a $380 \times 380$ píxeles y normalización con medias y desviaciones estándar de ImageNet).
- [ ] Programar la función de inferencia que decodifique los logits mediante `softmax` y devuelva en formato tabular el Top 5 de marca, modelo y año junto con enlaces de búsqueda/cotización de refacciones compatibles (p. ej. Mercado Libre o catálogo local).
- [ ] Construir una interfaz interactiva para el taller, refaccionaria o comprador donde pueda subir la fotografía del vehículo y visualizar las opciones sugeridas junto con alertas de confianza.
- [ ] Realizar pruebas experimentales con fotografías de vehículos en distintas condiciones de iluminación, ángulos y escenarios reales de taller o deshuesadero para documentar el desempeño real del modelo en la presentación final.

## 11. Referencias

1. **Jordo23.** (2024). *Vehicle Classifier - Dude, What's My Car? (Model Card)*. Hugging Face. [https://huggingface.co/Jordo23/vehicle-classifier](https://huggingface.co/Jordo23/vehicle-classifier)
2. **Tafazzoli, F., Frigui, H., & Nishiyama, K.** (2017). *A Large and Diverse Dataset for Improved Vehicle Make and Model Recognition (VMMRdb)*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops. [https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html)
3. **Instituto Nacional de Estadística y Geografía (INEGI).** (2025). *Parque Vehicular: Vehículos de motor registrados en circulación en México*. [https://www.inegi.org.mx/temas/vehiculos/](https://www.inegi.org.mx/temas/vehiculos/)
4. **Industria Nacional de Autopartes (INA).** (2025). *Estadísticas del mercado de autopartes y posventa (Aftermarket) en México*. [https://ina.com.mx/](https://ina.com.mx/)
5. **Procuraduría Federal del Consumidor (PROFECO).** (2025). *Derechos del consumidor en talleres mecánicos, refacciones y servicios automotrices*. Gobierno de México. [https://www.gob.mx/profeco](https://www.gob.mx/profeco)
6. **Universidad Iberoamericana León.** (2025). *Reflexionan en Ibero León sobre Inteligencia Artificial y Humanismo a partir de la encíclica Magnifica Humanitas*. [https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257](https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257)

