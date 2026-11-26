# Investigación de la problemática: Corroboración visual de vehículos y detección preventiva de placas sobrepuestas (CHESSCAR)

**Curso:** IN1050 · Herramientas de Procesamiento para IA · **Grupo:** A1 · **Equipo:** 1  
**Autores:** Raúl Chessani, Erik Aguirre, Cristopher Cortés y Daniel Juárez

---

## 1. El problema

Los sistemas actuales de lectura automática de placas (LPR/ANPR, por sus siglas en inglés) instalados en arcos carreteros, casetas y cámaras de videovigilancia urbana permiten leer los caracteres de una matrícula y consultar en segundos a qué automóvil y propietario pertenece dentro del padrón vehicular. Sin embargo, estos lectores tienen un punto ciego crítico: **leen la placa metálica, pero no verifican si la carrocería del vehículo físico coincide con el modelo registrado para esa matrícula**.

Este vacío operativo es aprovechado por la delincuencia común y organizada mediante el uso de **placas sobrepuestas o clonadas** —es decir, colocar láminas pertenecientes a un automóvil limpio y vigente sobre un vehículo robado o alterado— para:
1. **Evadir alertas de robo en arcos lectores:** Al consultar únicamente la placa, el sistema devuelve un estatus *"sin reporte de robo"*, permitiendo que la unidad circule libremente frente a cámaras de monitoreo.
2. **Cometer ilícitos ocultando la identidad real del vehículo:** Utilizar automóviles "clonados" dificulta el rastreo por parte de las autoridades de tránsito y centros de monitoreo (C4/C5).
3. **Retrasar la recuperación temprana:** Cuando no se detecta la incongruencia entre la placa y el automóvil físico en las primeras horas tras un robo, el vehículo suele ser desmantelado o trasladado fuera de la entidad.

### A quién afecta y magnitud del problema

Esta problemática afecta a los **propietarios de vehículos** (víctimas de robo o suplantación de identidad vehicular que reciben multas o vinculaciones indebidas), a las **autoridades de tránsito y seguridad vial (C4/C5)** y al **sistema de registro vehicular**. Su magnitud en México se respalda con los siguientes datos oficiales:

* **Parque vehicular superior a 58 millones de unidades (INEGI):** De acuerdo con el registro de *Vehículos de Motor Registrados en Circulación (VMRC)* del [Instituto Nacional de Estadística y Geografía (INEGI, 2025)](https://www.inegi.org.mx/temas/vehiculos/), en México circulan más de **58 millones de vehículos**, lo que vuelve inviable la inspección física manual en retenes frente al flujo diario en calles y carreteras.
* **Más de 100,000 robos vehiculares anuales (SESNSP):** Según las estadísticas de incidencia delictiva del [Secretariado Ejecutivo del Sistema Nacional de Seguridad Pública (SESNSP, 2025)](https://www.gob.mx/sesnsp), las fiscalías estatales registran anualmente más de **100,000 robos de vehículos** (sumando automóviles y motocicletas) y gestionan el **Registro Público Vehicular (REPUVE)** para su verificación jurídica.
* **Recuperación de vehículos asegurados y ventana crítica (AMIS):** De acuerdo con el [Centro Estadístico de la AMIS (2025)](https://centroestadisticoamis.mx/) y reportes de [AMIS Prensa (2025)](https://amisprensa.org/), el sector asegurador registra alrededor de **60,000 a 63,000 vehículos asegurados robados al año**, con una tasa de recuperación histórica de apenas **42 % a 45 %**; la propia AMIS destaca que las **primeras 4 a 6 horas** posteriores al robo son determinantes antes de que se alteren o sobrepongan placas.
* **Complejidad visual de más de 9,000 clases (CVPR):** En el ámbito científico, [Tafazzoli et al. (2017)](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html) documentaron en *VMMRdb* más de **9,000 combinaciones comerciales de marca, modelo y año**, demostrando que se requiere visión computacional especializada para distinguir automáticamente vehículos en vía pública.

![Contexto de robo vehicular y placas sobrepuestas en México](img/robo_placas_mexico.png)

```mermaid
flowchart TD
    A(["Vehículo cruza por cámara o punto de control"]) --> B["Sistema LPR lee la placa y consulta padrón (modelo y propietario)"]
    B --> C{"¿Método de verificación?"}
    C -->|Solo lectura de placa tradicional| D["Placa sin reporte de robo → paso libre aunque el auto sea otro"]
    C -->|Corroboración visual con CHESSCAR| E[["Clasificación Top-3: Jordo23/vehicle-classifier"]]
    E --> F{"¿El modelo registrado coincide con el Top 3?"}
    F -->|Sí| G(["Coincidencia confirmada: circulación normal"])
    F -->|No y confianza suficiente| H(["Discrepancia / posible fraude: señal preventiva al tránsito más cercano"])
```

---

## 2. Cómo se resuelve hoy

Actualmente, la verificación de placas y detección de inconsistencias vehiculares depende de lectores de caracteres sin validación visual, consultas manuales y operativos físicos. La siguiente tabla compara cuatro alternativas existentes y sus limitaciones:

| Solución o alternativa existente | Tipo | Qué ofrece | Limitaciones principales |
| :--- | :--- | :--- | :--- |
| **1. Arcos lectores de placas (LPR / ANPR) tradicionales** | Infraestructura vial óptica | Leen los caracteres de la matrícula mediante OCR y consultan en tiempo real si la placa tiene reporte de robo en bases gubernamentales. | **Ciegos ante placas sobrepuestas:** Si un auto robado porta la placa limpia de otro vehículo vigente, el arco no verifica si la carrocería física corresponde al modelo registrado y no dispara ninguna alerta. |
| **2. Consulta manual de placa en portal REPUVE** | Consulta ciudadana / oficial | Permite revisar gratuitamente si una matrícula o NIV cuenta con reporte de robo o aseguramiento ministerial. | **No detecta clonación por foto sola:** Consultar únicamente por placa arroja un resultado limpio cuando las láminas pertenecen a otro automóvil legal; verificar el NIV físico requiere detener el vehículo. |
| **3. Operativos y retenes físicos aleatorios de tránsito** | Supervisión presencial | Agentes de tránsito detienen vehículos para cotejar físicamente la tarjeta de circulación, las placas y el número de serie (NIV) en el tablero. | **Baja cobertura y altos costos:** Es imposible revisar manualmente una fracción significativa de los >58 millones de vehículos en circulación, además de generar demoras viales a ciudadanos sin irregularidades. |
| **4. Plataformas cerradas de analítica vehicular para C5** | Software propietario B2G | Suites comerciales de videovigilancia que integran detección de marca y color junto con lectura de placas en centros de mando. | **Costo prohibitivo y cajas negras:** Licencias gubernamentales muy costosas por cámara, código cerrado sin posibilidad de auditoría académica y menor granularidad para distinguir años-modelo específicos. |

---

## 3. Por qué con IA y por qué este modelo

### Qué hace mejor un modelo de IA

Corroborar si la carrocería de un automóvil coincide con la matrícula que porta es una tarea de **clasificación visual de grano fino (*fine-grained image classification*)**. Un operador en un centro de monitoreo que observa cientos de capturas por hora no puede recordar la silueta exacta de miles de modelos y generaciones; en cambio, una Red Neuronal Convolucional (CNN) especializada analiza en milisegundos rasgos discriminativos de parrilla, faros, calaveras y carrocería.

Al procesar la imagen, el modelo calcula una distribución de probabilidad mediante la función *Softmax* sobre las $K = 8,949$ clases entrenadas:

$$
P(y = c \mid x) = \frac{e^{z_c}}{\sum_{j=1}^{8949} e^{z_j}} \quad \text{para } c \in \{1, 2, \dots, 8949\}
$$

Considerando que el modelo tiene una asertividad de **$\approx 50\%$ en su primera predicción (Top-1)** debido a la similitud entre años consecutivos y alcanza **$\approx 75\text{--}80\%$ en sus primeras opciones (Top-3 / Top-5)**, cruzar el modelo registrado en la placa contra las **3 etiquetas más probables (Top 3)** y aplicar un umbral de confianza reduce falsas alarmas manteniendo alta sensibilidad ante fraudes reales (por ejemplo, una placa registrada para un sedán puesta sobre una camioneta o una marca distinta).

### Comparación con modelos alternativos de Hugging Face

Evaluamos cuatro modelos abiertos en Hugging Face para seleccionar el motor visual de **CHESSCAR**:

| Modelo en Hugging Face | Parámetros y arquitectura | Licencia | Ventajas | Desventajas |
| :--- | :--- | :--- | :--- | :--- |
| **[`Jordo23/vehicle-classifier`](https://huggingface.co/Jordo23/vehicle-classifier)** *(Elegido)* | **$\approx 19\text{M}$** (EfficientNet-B4 · $\approx 38\ \text{MB}$ en FP16) | **MIT License** (uso abierto permitido) | Reconoce **8,949 clases** completas de Marca + Modelo + Año (entrenado en VMMRdb con ~280,000 fotos); muy ligero y rápido para monitoreo. | Exactitud Top-1 de $\approx 50\%$ entre años consecutivos (se compensa evaluando el **Top 3** y aplicando umbral de confianza); sensible a tomas nocturnas u ocluidas. |
| **[`zededa/resnet50-cars`](https://huggingface.co/zededa/resnet50-cars)** | **$\approx 25.6\text{M}$** (ResNet-50 · $\approx 94\ \text{MB}$) | **Apache-2.0** (uso abierto permitido) | Alta exactitud Top-1 ($89.39\%$) en su conjunto reducido; exportado en ONNX. | **Solo cubre 196 clases** del dataset *Stanford Cars* (autos hasta 2012), insuficiente para la variedad vehicular que circula actualmente. |
| **[`dima806/car_models_image_detection`](https://huggingface.co/dima806/car_models_image_detection)** | **$\approx 85.8\text{M}$** (ViT-Base · $\approx 343\ \text{MB}$) | **Apache-2.0** (uso abierto permitido) | Buena exactitud ($84.1\%$) en marca y modelo general; compatible con `transformers`. | **No identifica el año del vehículo** (solo $\approx 350$ clases) y pesa $4.5\times$ más parámetros, elevando el costo de cómputo por cámara. |
| **[`Tanuj124/what-car-is-this-expanded`](https://huggingface.co/Tanuj124/what-car-is-this-expanded)** | **$\approx 4.45\text{M}$** (EfficientNet-B0) | **Non-commercial** (CC BY-NC 4.0) | Muy compacto y veloz en CPU; cubre 346 clases de 42 fabricantes. | **Licencia restrictiva no comercial** y baja granularidad de años específicos para detectar cambios de generación en placas clonadas. |

![Comparativa de modelos de clasificación vehicular en Hugging Face](img/comparativa_modelos.png)

Elegimos [`Jordo23/vehicle-classifier`](https://huggingface.co/Jordo23/vehicle-classifier) porque ofrece **45 veces más clases** que `zededa/resnet50-cars`, mantiene una entrada de alta resolución ($380 \times 380$ píxeles) con solo $\approx 19\text{M}$ de parámetros en [EfficientNet-B4 (Tan & Le, 2019)](https://arxiv.org/abs/1905.11946) y cuenta con licencia abierta **MIT**.

---

## 4. Usuarios y requisitos

### Quién lo usará
* **Operadores de centros de monitoreo vial (C4/C5):** Supervisan alertas generadas cuando un arco lector de placas detecta una discrepancia entre la matrícula y el automóvil fotografiado.
* **Agentes de tránsito cercanos en campo:** Reciben la señal preventiva con los datos del vehículo registrado y las 3 predicciones de IA para realizar la inspección física del NIV/VIN.
* **Auditores de control vehicular:** Revisan historiales estadísticos de falsos positivos y calidad de captura de cámaras.

### Lista de requisitos del sistema
1. **RF-01 · Recepción de imagen y placa:** Aceptar fotografías (`JPG`/`PNG`) verificando canales `RGB`, junto con la matrícula detectada por el sistema LPR (o simulada en el prototipo).
2. **RF-02 · Consulta de datos asociados a la placa:** Mostrar la marca, el modelo, el año y el propietario asociados a la placa en el padrón (usando datos ficticios/simulados en `app.py` por privacidad).
3. **RF-03 · Preprocesamiento a $380 \times 380$:** Redimensionar y normalizar la fotografía con las medias y desviaciones de ImageNet.
4. **RF-04 · Clasificación Top 3 con `Jordo23/vehicle-classifier`:** Calcular probabilidades con `torch.softmax` y devolver las **3 etiquetas más probables** con su porcentaje de confianza.
5. **RF-05 · Corroboración y señal preventiva al tránsito:** Comparar el modelo registrado en la placa contra el Top 3 detectado; si hay discrepancia y se supera el umbral mínimo de confianza, emitir una **alerta preventiva al tránsito más cercano**.
6. **RF-06 · Filtro de calidad fotográfica:** Si la confianza es inferior al umbral mínimo (foto oscura, borrosa u ocluida), evitar alertas falsas y solicitar revisión manual.
7. **RNF-01 · Respuesta ágil:** Ejecutar el preprocesamiento, inferencia y cruce en **menos de 3 segundos** con pesos estimados de $\approx 38\ \text{MB}$ ($\text{FP16}$).
8. **RNF-02 · Privacidad por diseño:** Procesar imágenes en memoria volátil, eliminar metadatos EXIF y restringir la consulta de propietarios reales exclusivamente a autoridades facultadas.

---

## 5. Impacto ético

Fundamentamos este análisis en la encíclica ***Magnifica Humanitas: Sobre la custodia de la persona humana en el tiempo de la inteligencia artificial***, reflexionada en la [Universidad Iberoamericana León (2025)](https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257) y en la [IBERO Ciudad de México (2025)](https://prensa.ibero.mx/es-MX/nota/dignidad-frente-al-algoritmo-el-llamado-del-papa-a-frenar-el-monopolio-de-la-ia), que advierte sobre el peligro de convertir la tecnología en un instrumento de vigilancia o de delegar en algoritmos decisiones que afectan la libertad y derechos de las personas.

1. **Privacidad de los datos y vigilancia:** Vincular placas vehiculares con nombres de propietarios involucra datos personales sensibles protegidos por la LFPDPPP, y las fotos pueden captar rostros o coordenadas GPS (EXIF). Para mitigarlo, nuestro prototipo `app.py` emplea únicamente un **padrón simulado ficticio**, descarta la fotografía tras clasificarla sin almacenarla y plantea que cualquier integración real opere bajo autorización legal exclusiva de corporaciones de tránsito, nunca para vigilancia masiva indiscriminada ni uso comercial privado.
2. **Sesgos heredados y falsos positivos:** El dataset [**VMMRdb**](https://github.com/faezetta/VMMRdb) proviene de Estados Unidos (modelos 1950–2016). Por ello, modelos subcompactos muy comunes en México (*Nissan Tsuru*, *Chevrolet Chevy*, *VW Pointer*), vehículos recientes o fotos nocturnas presentan menor asertividad. Si el sistema emitiera sanciones automáticas ante una clasificación fallida ($\approx 50\%$ Top-1), **perjudicaría injustamente a conductores de autos económicos, antiguos o modificados**, provocándoles detenciones o molestias innecesarias.
3. **Quién responde si se equivoca (*human-in-the-loop*):** Siguiendo a *Magnifica Humanitas*, ninguna máquina puede imputar delitos ni sustituir el juicio humano. Por eso **CHESSCAR** aplica un umbral de confianza y envía únicamente una **señal preventiva** al tránsito más cercano: el agente de tránsito y el centro de monitoreo verifican visualmente el automóvil y corroboran físicamente el NIV/VIN y tarjeta de circulación antes de cualquier medida legal, recayendo la responsabilidad institucional en la autoridad vial competente.
4. **Costo energético de la infraestructura:** Frente a modelos de visión gigantes, **EfficientNet-B4** ($\approx 19\text{M}$ parámetros, $\approx 38\ \text{MB}$ estimados en FP16) requiere en una GPU NVIDIA T4 ($70\ \text{W}$ TDP) aproximadamente $\approx 0.02\ \text{s}$ por imagen, con un consumo mínimo estimado por consulta:

$$
E_{\text{inferencia}} \approx 70\ \text{W} \times 0.02\ \text{s} = 1.4\ \text{Joules} \approx 3.89 \times 10^{-7}\ \text{kWh}
$$

Al reutilizar pesos abiertos preentrenados sin entrenar desde cero sobre las 280,000 fotos de VMMRdb, se reduce drásticamente la huella energética del proyecto.

---

## 6. Referencias

1. **Jordo23.** (2024). *Vehicle Classifier - Dude, What's My Car? (Model Card)*. Hugging Face. [https://huggingface.co/Jordo23/vehicle-classifier](https://huggingface.co/Jordo23/vehicle-classifier)
2. **Tafazzoli, F., Frigui, H., & Nishiyama, K.** (2017). *A Large and Diverse Dataset for Improved Vehicle Make and Model Recognition*. IEEE CVPR Workshops. [https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w9/html/Tafazzoli_A_Large_and_CVPR_2017_paper.html)
3. **Tafazzoli, F.** (2017). *VMMRdb: Vehicle Make and Model Recognition Database*. GitHub. [https://github.com/faezetta/VMMRdb](https://github.com/faezetta/VMMRdb)
4. **Tan, M., & Le, Q. V.** (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML / arXiv. [https://arxiv.org/abs/1905.11946](https://arxiv.org/abs/1905.11946)
5. **Instituto Nacional de Estadística y Geografía (INEGI).** (2025). *Parque Vehicular: Vehículos de motor registrados en circulación en México*. [https://www.inegi.org.mx/temas/vehiculos/](https://www.inegi.org.mx/temas/vehiculos/)
6. **Secretariado Ejecutivo del Sistema Nacional de Seguridad Pública (SESNSP).** (2025). *Incidencia delictiva y Registro Público Vehicular (REPUVE)*. Gobierno de México. [https://www.gob.mx/sesnsp](https://www.gob.mx/sesnsp)
7. **Asociación Mexicana de Instituciones de Seguros (AMIS).** (2025). *Centro Estadístico del Sector Asegurador: Reporte de robo y recuperación de vehículos*. [https://centroestadisticoamis.mx/](https://centroestadisticoamis.mx/)
8. **Asociación Mexicana de Instituciones de Seguros (AMIS Prensa).** (2025). *Estadísticas sobre robo de vehículos asegurados y recuperación oportuna*. [https://amisprensa.org/](https://amisprensa.org/)
9. **Universidad Iberoamericana León.** (2025). *Reflexionan en Ibero León sobre Inteligencia Artificial y Humanismo a partir de la encíclica Magnifica Humanitas*. [https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257](https://www.iberoleon.mx/articulo/reflexionan-en-ibero-leon-sobre-inteligencia-artificial-y-humanismo-a-partir-de-la-enciclica-magnifica-humanitas-1780438257)
10. **Universidad Iberoamericana Ciudad de México.** (2025). *Dignidad frente al algoritmo: el llamado del Papa a frenar el monopolio de la IA (Magnifica Humanitas)*. [https://prensa.ibero.mx/es-MX/nota/dignidad-frente-al-algoritmo-el-llamado-del-papa-a-frenar-el-monopolio-de-la-ia](https://prensa.ibero.mx/es-MX/nota/dignidad-frente-al-algoritmo-el-llamado-del-papa-a-frenar-el-monopolio-de-la-ia)
11. **ZEDEDA.** (2024). *ResNet50 - Stanford Cars Classification (`zededa/resnet50-cars`)*. Hugging Face. [https://huggingface.co/zededa/resnet50-cars](https://huggingface.co/zededa/resnet50-cars)
12. **Dima806.** (2024). *Car Models Image Detection ViT (`dima806/car_models_image_detection`)*. Hugging Face. [https://huggingface.co/dima806/car_models_image_detection](https://huggingface.co/dima806/car_models_image_detection)
13. **Tanuj124.** (2025). *What Car Is This Expanded (`Tanuj124/what-car-is-this-expanded`)*. Hugging Face. [https://huggingface.co/Tanuj124/what-car-is-this-expanded](https://huggingface.co/Tanuj124/what-car-is-this-expanded)
