# Investigación de la problemática: Identificación vehicular automatizada para el mercado de refacciones usadas y deshuesaderos (CHESSCAR)

**Curso:** IN1050 · Herramientas de Procesamiento para IA · **Grupo:** A1 · **Equipo:** 1  
**Autores:** Raúl Chessani, Erik Aguirre, Cristopher Cortés y Daniel Juárez

---

## 1. El problema

Cuando un conductor sufre un choque leve o requiere reemplazar una pieza exterior de su automóvil —como un faro, una salpicadera, una parrilla, una fascia o un retrovisor—, acudir al mercado de autopartes usadas (deshuesaderos o "yonkes") y plataformas digitales como Facebook Marketplace suele convertirse en un proceso lento y propenso a errores. La razón técnica es la misma en toda la industria de posventa: para garantizar que una refacción embone físicamente y coincida en conectores eléctricos o sujeciones, es indispensable conocer con exactitud la **marca, el modelo y el año (MMY: *Make, Model, and Year*)** tanto del vehículo que necesita la pieza como del vehículo donador.

En la práctica diaria de deshuesaderos, refaccionarias y talleres de hojalatería, esta identificación casi nunca se realiza mediante documentos formales:
1. **Consultas masivas sin datos técnicos por WhatsApp:** Los encargados de yonkes y refaccionarias reciben decenas o cientos de fotografías diarias por WhatsApp de clientes o mecánicos preguntando *"¿le queda a mi carro?"* o de proveedores mostrando un vehículo siniestrado en corralón preguntando *"¿qué carro es este para desarmarlo?"*.
2. **Similitud visual entre años-modelo consecutivos:** Dos generaciones o rediseños (*facelifts*) de un mismo sedán lucen prácticamente idénticos a simple vista, pero cambian los puntos de montaje de faros, el arnés eléctrico o las dimensiones de la defensa.
3. **Devoluciones y pérdidas económicas:** Comprar o enviar por paquetería una pieza usada incompatible genera reclamos, fletes perdidos, inventario inmovilizado y semanas de taller detenido para el propietario del vehículo.

### A quién afecta y magnitud del problema

Esta problemática afecta directamente a los **dueños y vendedores de deshuesaderos (yonkes) y refaccionarias independientes**, a los **talleres de mecánica y hojalatería**, y a los **compradores particulares de autopartes** que buscan ahorrar frente al costo de refacciones nuevas de agencia. Su magnitud en México se respalda con los siguientes datos oficiales:

* **Parque vehicular envejecido superior a 58 millones de unidades (INEGI / INA):** Según el registro de *Vehículos de Motor Registrados en Circulación (VMRC)* del [Instituto Nacional de Estadística y Geografía (INEGI, 2025)](https://www.inegi.org.mx/temas/vehiculos/), México supera los **58 millones de vehículos en circulación**, con una **edad promedio de 16.2 años** reportada por la [Industria Nacional de Autopartes (INA, 2025)](https://ina.com.mx/), lo que mantiene alta la demanda de refacciones.
* **Mercado *aftermarket* de 47,600 millones de dólares anuales (INA):** Según la [INA (2025)](https://ina.com.mx/), el mercado de posventa automotriz en México suma **47,600 millones de dólares** (**35,400 millones** en refacciones y **12,200 millones** en servicios), destacando **partes eléctricas (19.3 %)**, **transmisiones (9.8 %)**, **interiores (9.1 %)**, **motor (8.0 %)** y **suspensión (6.7 %)**.
* **Protección al consumidor en refacciones y talleres (PROFECO):** La [PROFECO (2025)](https://www.gob.mx/profeco) registra inconformidades recurrentes en talleres mecánicos y venta de autopartes por piezas inadecuadas o incompatibles y falta de comprobación de garantías.
* **Complejidad visual de más de 9,000 clases (CVPR):** [Tafazzoli et al. (2017)](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html) documentaron en *VMMRdb* más de **9,000 combinaciones comerciales de marca, modelo y año** con alta similitud visual entre años consecutivos.

![Contexto del mercado de refacciones y autopartes en México](img/mercado_autopartes_mexico.png)

```mermaid
flowchart TD
    A(["Foto del auto en taller, yonke o calle"]) --> B["Recepción en WhatsApp o mostrador"]
    B --> C{"¿Método de identificación?"}
    C -->|Revisión a ojo y memoria| D["Consultas manuales y duda entre años (15 a 40 min)"]
    D --> E{"¿Año y generación correctos?"}
    E -->|No: error en facelift o versión| F(["Compra de pieza incompatible y devolución costosa"])
    C -->|Asistido con CHESSCAR| G[["Inferencia Top-5: Jordo23/vehicle-classifier"]]
    G --> H["Cruce inmediato de compatibilidad y enlace de cotización"]
    E -->|Sí| H
    H --> I(["Venta rápida de refacción correcta y cliente satisfecho"])
```

---

## 2. Cómo se resuelve hoy

Actualmente, deshuesaderos, refaccionarias y compradores recurren a procesos manuales, catálogos basados en número de serie o búsqueda libre en plataformas digitales. La siguiente tabla compara cuatro alternativas existentes y sus limitaciones:

| Solución o alternativa existente | Tipo | Qué ofrece | Limitaciones principales |
| :--- | :--- | :--- | :--- |
| **1. Identificación "a ojo" y consultas por WhatsApp en deshuesaderos (yonkes)** | Proceso manual | El comprador o mecánico envía fotos del auto o la pieza dañada por WhatsApp y el encargado del yonke intenta reconocer el año de memoria o comparando físicamente en el patio. | **Lento, dependiente de una sola persona y propenso a error:** No escala ante decenas de mensajes diarios; confundir un año de transición (*facelift*) provoca enviar piezas que no embonan. |
| **2. Catálogos por VIN o número de parte OEM (AutoZone / agencias)** | Consulta en base de datos | Al ingresar los 17 caracteres del VIN o el código grabado en la pieza original, arroja el catálogo exacto de reemplazos nuevos. | **Inoperante sin documento o con piezas borradas:** En un deshuesadero, en autos chocados o en ventas por foto en la calle no se tiene acceso al VIN ni a la tarjeta de circulación; además, el código OEM suele borrarse por corrosión o impacto. |
| **3. Búsqueda directa en Mercado Libre o Facebook Marketplace** | Plataforma de comercio | Permite buscar refacciones por texto libre (ej. *"faro Jetta 2016"*) y comparar precios entre vendedores y desguaces locales. | **Asume que el usuario ya sabe el año exacto del auto:** Si el comprador o vendedor de Marketplace se equivoca en el año o generación al publicar o buscar, la plataforma muestra piezas incompatibles y dispara las devoluciones. |
| **4. Sistemas profesionales de intercambio (Hollander Interchange)** | Software B2B extranjero | Bases de datos industriales de EE. UU. que mapean qué piezas usadas de un año son intercambiables con otros modelos. | **Costo elevado y barrera técnica:** Licencias costosas diseñadas para grandes desguaces estadounidenses en inglés, desconectadas del inventario cotidiano de refaccionarias y yonkes en México y Latinoamérica. |

---

## 3. Por qué con IA y por qué este modelo

### Qué hace mejor un modelo de IA

Identificar marca, modelo y año a partir de una fotografía exterior es un problema clásico de **clasificación visual de grano fino (*fine-grained image classification*)**. Mientras que un cliente particular o un ayudante de taller puede confundir fácilmente dos años consecutivos de un sedán o camioneta, una Red Neuronal Convolucional (CNN) entrenada sobre cientos de miles de vehículos detecta patrones geométricos sutiles en la parrilla, faros, calaveras, molduras y caída del poste C.

El uso de IA procesa la fotografía en milisegundos, estandariza la respuesta y entrega una distribución de probabilidad mediante la función *Softmax* sobre las $K = 8,949$ clases del modelo:

$$
P(y = c \mid x) = \frac{e^{z_c}}{\sum_{j=1}^{8949} e^{z_j}} \quad \text{para } c \in \{1, 2, \dots, 8949\}
$$

Al extraer el **Top 5 de predicciones**, el modelo alcanza una exactitud de **75 % a 80 %** (frente al $\approx 50\%$ en Top-1), reduciendo un catálogo de casi 9,000 vehículos a los 5 candidatos más probables con su porcentaje de confianza para verificar compatibilidad de autopartes y cotizar en un clic.

### Comparación con modelos alternativos de Hugging Face

Evaluamos cuatro modelos abiertos en Hugging Face para seleccionar el motor visual de **CHESSCAR**:

| Modelo en Hugging Face | Parámetros y arquitectura | Licencia | Ventajas | Desventajas |
| :--- | :--- | :--- | :--- | :--- |
| **[`Jordo23/vehicle-classifier`](https://huggingface.co/Jordo23/vehicle-classifier)** *(Elegido)* | **$\approx 19\text{M}$** (EfficientNet-B4 · $\approx 38\ \text{MB}$ en FP16) | **MIT License** (comercial permitida) | Reconoce **8,949 clases** completas de Marca + Modelo + Año (entrenado en VMMRdb con ~280,000 fotos); muy ligero; incluye pesos PyTorch y ONNX. | Exactitud Top-1 de $\approx 50\%$ por similitud entre años (mitigada usando Top-5 de 75–80 %); requiere foto clara del vehículo completo o frontal/lateral. |
| **[`zededa/resnet50-cars`](https://huggingface.co/zededa/resnet50-cars)** | **$\approx 25.6\text{M}$** (ResNet-50 · $\approx 94\ \text{MB}$) | **Apache-2.0** (comercial permitida) | Alta exactitud Top-1 ($89.39\%$) en su conjunto de prueba; exportado en ONNX. | **Solo cubre 196 clases** del dataset *Stanford Cars* (autos hasta 2012), insuficiente para la variedad de vehículos que llegan a refaccionarias y yonkes. |
| **[`dima806/car_models_image_detection`](https://huggingface.co/dima806/car_models_image_detection)** | **$\approx 85.8\text{M}$** (ViT-Base · $\approx 343\ \text{MB}$) | **Apache-2.0** (comercial permitida) | Buena exactitud ($84.1\%$) para marca y línea general; integración directa con `transformers`. | **No identifica el año del vehículo** (solo $\approx 350$ clases de marca y modelo), dato crítico porque las piezas cambian entre generaciones; es $4.5\times$ más pesado. |
| **[`Tanuj124/what-car-is-this-expanded`](https://huggingface.co/Tanuj124/what-car-is-this-expanded)** | **$\approx 4.45\text{M}$** (EfficientNet-B0) | **Non-commercial** (CC BY-NC 4.0) | Muy ligero y rápido en CPU; agrupa 346 clases de 42 fabricantes. | **Licencia no comercial** (impide cobrar suscripción a yonkes o comisiones por venta) y baja cobertura de años específicos. |

![Comparativa de modelos de clasificación vehicular en Hugging Face](img/comparativa_modelos.png)

Elegimos [`Jordo23/vehicle-classifier`](https://huggingface.co/Jordo23/vehicle-classifier) porque ofrece **45 veces más clases** con año específico que `zededa/resnet50-cars`, mantiene un peso compacto gracias a su arquitectura [EfficientNet-B4 (Tan & Le, 2019)](https://arxiv.org/abs/1905.11946) con entrada de $380 \times 380$ píxeles, y cuenta con licencia **MIT** apta para comercialización en el mercado de refacciones.

---

## 4. Usuarios y requisitos

### Quién lo usará y modelo de negocio
* **Dueños y vendedores de deshuesaderos (yonkes) y refaccionarias:** Reciben fotos de clientes o autos recién llegados para desarme y necesitan identificar rápidamente marca, modelo, año y compatibilidades sin perder tiempo contestando manualmente por WhatsApp.
* **Talleres mecánicos y de hojalatería:** Necesitan confirmar la generación exacta de un vehículo en reparación para solicitar autopartes usadas o nuevas sin margen de error.
* **Compradores particulares de autopartes:** Toman una foto a su carro o a un donador para cotizar directamente la pieza que buscan.
* **Sostenibilidad comercial (modelo de negocio):** Suscripción mensual accesible para deshuesaderos y refaccionarias (gestión ágil de consultas e inventario) y/o comisión por referencia hacia enlaces de compra en plataformas como Mercado Libre o desguaces locales asociados.

### Lista de requisitos del sistema
1. **RF-01 · Recepción y validación de imagen:** Aceptar fotografías en formato `JPG` o `PNG` y verificar que contengan tres canales de color (`RGB`).
2. **RF-02 · Preprocesamiento a $380 \times 380$:** Redimensionar la imagen a $380 \times 380$ píxeles y normalizarla con los parámetros de ImageNet ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
3. **RF-03 · Inferencia con `Jordo23/vehicle-classifier`:** Ejecutar el pase frontal en PyTorch (`timm`) u ONNX sobre las 8,949 clases del modelo.
4. **RF-04 · Reporte del Top 5 y enlace de cotización:** Entregar las 5 predicciones más probables (`Marca Modelo Año`) decodificadas con `class_mapping.csv`, su porcentaje de confianza y un enlace sugerido de búsqueda de refacciones compatibles (p. ej. Mercado Libre o catálogo local).
5. **RF-05 · Alerta de calidad fotográfica:** Emitir un aviso cuando la confianza sea baja por oclusión severa del choque, oscuridad o ángulo extremo, solicitando otra toma más amplia.
6. **RNF-01 · Rendimiento en la nube:** Ejecutar cada inferencia en **menos de 3 segundos** dentro de Google Colab con GPU utilizando solo $\approx 38\ \text{MB}$ estimados para los pesos en $\text{FP16}$.
7. **RNF-02 · Privacidad por diseño:** Procesar las imágenes en memoria volátil sin almacenar permanentemente fotografías ni metadatos de ubicación de los clientes.

---

## 5. Impacto ético

Sustentamos nuestro análisis ético en la encíclica ***Magnifica Humanitas: Sobre la custodia de la persona humana en el tiempo de la inteligencia artificial***, analizada por académicos de la [Universidad Iberoamericana León (2025)](https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257) y de la [IBERO Ciudad de México (2025)](https://prensa.ibero.mx/es-MX/nota/dignidad-frente-al-algoritmo-el-llamado-del-papa-a-frenar-el-monopolio-de-la-ia), la cual subraya que la tecnología nunca es neutral y debe ponerse al servicio del bien común y la dignidad de las personas.

1. **Privacidad y prevención del mercado ilícito:** Las fotos tomadas en la calle o talleres pueden incluir placas, rostros y metadatos **EXIF** (GPS), además del riesgo de facilitar la venta de piezas provenientes de robo de vehículos. Para mitigarlo, **CHESSCAR** elimina metadatos EXIF al convertir la foto a un tensor RGB, descarta la imagen tras la consulta y se enfoca en negocios establecidos recomendando verificar la procedencia legal (REPUVE / factura de salvamento).
2. **Sesgos heredados y a quién perjudicarían:** El dataset [**VMMRdb**](https://github.com/faezetta/VMMRdb) fue recolectado en Estados Unidos (modelos 1950–2016), heredando un **sesgo geográfico y socioeconómico**: subcompactos comunes en México (*Nissan Tsuru*, *Chevrolet Chevy*, *VW Pointer*) o autos muy golpeados presentan menor exactitud. Esto perjudicaría a **talleres pequeños y propietarios de autos económicos o antiguos** si no hubiera revisión humana.
3. **Quién responde si se equivoca:** Acorde con *Magnifica Humanitas*, la responsabilidad nunca recae en la máquina. **CHESSCAR** opera bajo supervisión humana (*human-in-the-loop*) entregando un **Top 5 orientativo**. El **refaccionario, mecánico o comprador** valida físicamente la pieza y el establecimiento vendedor responde ante garantías conforme a [PROFECO](https://www.gob.mx/profeco).
4. **Costo energético de la infraestructura:** Elegimos **EfficientNet-B4** ($\approx 19\text{M}$ parámetros, $\approx 38\ \text{MB}$ en pesos FP16) bajo demanda en Google Colab con GPU NVIDIA T4 ($70\ \text{W}$ TDP), en lugar de modelos multimodales gigantes. Con $\approx 0.02\ \text{s}$ por inferencia, el consumo estimado es mínimo:

$$
E_{\text{inferencia}} \approx 70\ \text{W} \times 0.02\ \text{s} = 1.4\ \text{Joules} \approx 3.89 \times 10^{-7}\ \text{kWh}
$$

Al reutilizar un modelo preentrenado abierto en lugar de entrenar desde cero sobre las 280,000 imágenes de VMMRdb, evitamos emisiones innecesarias de $\text{CO}_2$, demostrando que es posible impulsar negocios locales con modelos ligeros y sostenibles.

---

## 6. Referencias

1. **Jordo23.** (2024). *Vehicle Classifier - Dude, What's My Car? (Model Card)*. Hugging Face. [https://huggingface.co/Jordo23/vehicle-classifier](https://huggingface.co/Jordo23/vehicle-classifier)
2. **Tafazzoli, F., Frigui, H., & Nishiyama, K.** (2017). *A Large and Diverse Dataset for Improved Vehicle Make and Model Recognition*. IEEE CVPR Workshops. [https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html)
3. **Tafazzoli, F.** (2017). *VMMRdb: Vehicle Make and Model Recognition Database*. GitHub. [https://github.com/faezetta/VMMRdb](https://github.com/faezetta/VMMRdb)
4. **Tan, M., & Le, Q. V.** (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML / arXiv. [https://arxiv.org/abs/1905.11946](https://arxiv.org/abs/1905.11946)
5. **Instituto Nacional de Estadística y Geografía (INEGI).** (2025). *Parque Vehicular: Vehículos de motor registrados en circulación en México*. [https://www.inegi.org.mx/temas/vehiculos/](https://www.inegi.org.mx/temas/vehiculos/)
6. **Industria Nacional de Autopartes (INA).** (2025). *Estadísticas del mercado de autopartes y posventa (Aftermarket) en México*. [https://ina.com.mx/](https://ina.com.mx/)
7. **Procuraduría Federal del Consumidor (PROFECO).** (2025). *Derechos del consumidor en talleres mecánicos, refacciones y servicios automotrices*. Gobierno de México. [https://www.gob.mx/profeco](https://www.gob.mx/profeco)
8. **Universidad Iberoamericana León.** (2025). *Reflexionan en Ibero León sobre Inteligencia Artificial y Humanismo a partir de la encíclica Magnifica Humanitas*. [https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257](https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257)
9. **Universidad Iberoamericana Ciudad de México.** (2025). *Dignidad frente al algoritmo: el llamado del Papa a frenar el monopolio de la IA (Magnifica Humanitas)*. [https://prensa.ibero.mx/es-MX/nota/dignidad-frente-al-algoritmo-el-llamado-del-papa-a-frenar-el-monopolio-de-la-ia](https://prensa.ibero.mx/es-MX/nota/dignidad-frente-al-algoritmo-el-llamado-del-papa-a-frenar-el-monopolio-de-la-ia)
10. **ZEDEDA.** (2024). *ResNet50 - Stanford Cars Classification (`zededa/resnet50-cars`)*. Hugging Face. [https://huggingface.co/zededa/resnet50-cars](https://huggingface.co/zededa/resnet50-cars)
11. **Dima806.** (2024). *Car Models Image Detection ViT (`dima806/car_models_image_detection`)*. Hugging Face. [https://huggingface.co/dima806/car_models_image_detection](https://huggingface.co/dima806/car_models_image_detection)
12. **Tanuj124.** (2025). *What Car Is This Expanded (`Tanuj124/what-car-is-this-expanded`)*. Hugging Face. [https://huggingface.co/Tanuj124/what-car-is-this-expanded](https://huggingface.co/Tanuj124/what-car-is-this-expanded)
