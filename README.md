# Diagnóstico y Clasificación Automatizada de Patologías Foliares en Tomate (*Solanum lycopersicum*)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrickmurayari/tpi-ia-patologias-tomate)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

Trabajo Práctico Integrador — **Inteligencia Artificial: "De una situación real a una solución de IA"**.

📄 **Informe Formal del Proyecto:** [Acceder al Informe Completo en PDF](informe/informe_final.pdf)

---

## 1. Problema y Datos

### Situación y Propósito
En la producción hortícola periurbana bonaerense (p. ej., cinturones productivos de las cuencas de Luján y La Plata), la detección tardía de enfermedades foliares en cultivos de tomate (*Solanum lycopersicum*) provoca pérdidas severas de rendimiento o induce a la aplicación preventiva indiscriminada de agroquímicos de amplio espectro. Esta práctica incrementa los costos operativos del pequeño y mediano productor, degrada los suelos y contamina napas freáticas.

Este proyecto desarrolla una **prueba de concepto reproducible** basada en visión por computadora que clasifica fotografías de hojas de tomate en **10 categorías** (9 afecciones fitopatológicas frecuentes y un grupo de control sano). El objetivo es brindar un triaje temprano que permita aplicar tratamientos focalizados según el agente causal (hongo, bacteria o virus) y evitar intervenciones químicas sobre plantas sanas.

### Procedencia y Curación de los Datos
* **Fuente primaria institucional:** Subconjunto de tomate (*Tomato*) de la base de datos abierta **PlantVillage**, recolectada y etiquetada por especialistas en fitopatología de *Pennsylvania State University* y *EPFL* ([Repositorio oficial](https://github.com/spmohanty/PlantVillage-Dataset)).
* **Limpieza y control de fuga de datos (*Data Leakage*):** Tras indexar el subconjunto original y aplicar deduplicación estricta mediante hashes criptográficos MD5, se consolidaron **18.146 imágenes únicas** ($256 \times 256$ px, RGB).
* **Partición estratificada:** Se fijó una división reproducible (`random_state = 42`) almacenada en [`data/tomate_splits_seed42.csv`](data/tomate_splits_seed42.csv) en tres conjuntos disjuntos:
  * **Entrenamiento (`train` - 70%):** 12.702 imágenes.
  * **Validación (`val` - 15%):** 2.722 imágenes.
  * **Evaluación final (`test` - 15%):** 2.722 imágenes.
* **Desbalance observado:** Existe una asimetría de **14:1** entre la clase mayoritaria (`Tomato_Yellow_Leaf_Curl_Virus`, 5.357 muestras) y la minoritaria (`Tomato_mosaic_virus`, 373 muestras), lo que justifica el uso de pérdida ponderada y evaluación mediante **Macro F1-Score**.

---

## 2. Enfoque e Implementación

Para contrastar la necesidad real de aprendizaje profundo frente a métodos tradicionales de procesamiento de imágenes, se implementaron dos paradigmas sobre idénticas particiones:

1. **Alternativa Sencilla (*Baseline* Clásico):**
   * **Representación:** Extracción manual de un vector de **102 atributos tabulares** por imagen: 96 bins de histogramas normalizados en el espacio de color **HSV** (32 por canal, capturando clorosis y necrosis) y 6 estadísticos de gradientes espaciales (filtros de **Sobel X/Y** y **Laplaciano** en escala de grises).
   * **Modelado:** Comparación entre *Regresión Logística regularizada ($L_2$)* y *Random Forest* con balanceo de clases (`class_weight="balanced"`).
2. **Enfoque Avanzado (*Deep Learning* + Explicabilidad):**
   * **Arquitectura:** *Transfer Learning* y *Fine-Tuning* sobre **ResNet-18** preentrenada en ImageNet, reemplazando la capa clasificadora final por un bloque `Dropout(0.3) -> Linear(512, 10)`.
   * **Entrenamiento:** Optimización con `AdamW` ($lr = 3 \times 10^{-4}$), scheduler `ReduceLROnPlateau`, `CrossEntropyLoss` ponderada inversamente a la frecuencia de clase y *Data Augmentation* geométrico/fotométrico aplicado exclusivamente en `train`.
   * **Interpretabilidad:** Implementación de **Grad-CAM** (*Gradient-weighted Class Activation Mapping*) sobre el último bloque residual (`layer4`) para auditar qué regiones de la imagen activan cada diagnóstico.

### Estructura del Repositorio

```text
tpi-ia-patologias-tomate/
├── README.md                                  # Documentación principal y guía de ejecución
├── data/
│   └── tomate_splits_seed42.csv               # Manifiesto reproducible Train / Val / Test (18.146 registros)
├── notebooks/
│   ├── 01_eda_y_particion.ipynb               # Descarga selectiva, deduplicación MD5, EDA y split estratificado
│   ├── 02_baseline_clasico.ipynb              # Extracción HSV + Sobel/Laplaciano y entrenamiento Random Forest
│   └── 03_resnet_y_gradcam.ipynb              # Fine-tuning ResNet-18 (GPU T4), evaluación y mapas Grad-CAM
└── informe/
    ├── informe_final.pdf                      # Documento técnico formal del proyecto
    └── fuente_latex.zip                       # Código fuente en LaTeX (Overleaf)
```

---

## 3. Ejecución y Resultados

### Cómo reproducir la solución
Los notebooks están diseñados para ejecutarse de forma autónoma en **Google Colab** (sin requerir descarga manual previa de los 18.000 archivos):

1. Abrir [`notebooks/01_eda_y_particion.ipynb`](notebooks/01_eda_y_particion.ipynb) para verificar la descarga mediante `git sparse-checkout` desde el repositorio oficial de PlantVillage y la generación del manifiesto.
2. Ejecutar [`notebooks/02_baseline_clasico.ipynb`](notebooks/02_baseline_clasico.ipynb) (entorno CPU estándar) para extraer los atributos HSV/textura y reproducir las métricas base.
3. Ejecutar [`notebooks/03_resnet_y_gradcam.ipynb`](notebooks/03_resnet_y_gradcam.ipynb) activando el acelerador **GPU T4** (`Entorno de ejecución -> Cambiar tipo de entorno -> GPU T4`) para entrenar ResNet-18 durante 10 épocas (~3 minutos) y generar las visualizaciones Grad-CAM.

### Comparativa Cuantitativa en el Conjunto de Prueba (`Test` — 2.722 imágenes)

| Modelo / Enfoque | Accuracy Global | Macro F1-Score | Weighted F1 | Recall `Early_blight` | Recall `healthy` (Sano) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1:** Regresión Logística ($L_2$) | 90,19% *(Val)* | 89,20% *(Val)* | — | — | — |
| **Baseline 2:** Random Forest (100 árboles) | 95,59% | 95,41% | 95,56% | 82,00% | 99,16% |
| **Modelo Final:** **ResNet-18 (Fine-Tuned)** | **98,27%** | **98,22%** | **98,27%** | **98,67%** | **100,00%** |

#### Hallazgos Principales
* **Superación del límite espacial del color:** El *baseline* clásico confunde frecuentemente el Tizón Temprano (`Early_blight`, Recall = 82,0%) con la Mancha Bacteriana (`Bacterial_spot`) debido a que ambos comparten tonalidades marrones/amarillentas similares en histogramas globales. **ResNet-18 eleva el Recall de `Early_blight` al 98,67%** (+16,67 pp), capturando la morfología espacial de los anillos concéntricos característicos del hongo *Alternaria solani*.
* **Cero falsas alarmas sobre cultivo sano:** ResNet-18 alcanza un **100% de Recall en la clase `healthy`**, evitando recomendar fumigaciones innecesarias en plantas sanas.
* **Auditoría visual con Grad-CAM:** Los mapas de activación confirman que la red focaliza su atención sobre las pústulas y zonas necróticas de la hoja sin apoyarse en el fondo uniforme. En los casos de error aislados (e.g., hojas con clorosis severa confundidas entre `Bacterial_spot` y `TYLCV`), la probabilidad de salida cae por debajo del 70%.

---

## 4. Uso en la Situación Real, Limitaciones y Precauciones

### Flujo de Integración Operativa
1. **Entrada:** El productor o técnico recorre el invernáculo o lote y captura con un teléfono móvil una fotografía en primer plano de una hoja con sintomatología sospechosa.
2. **Procesamiento y Salida:** El sistema devuelve la patología más probable, su nivel de confianza (probabilidad Softmax) y el mapa de calor Grad-CAM superpuesto.
3. **Decisión habilitada:** Si el diagnóstico supera el umbral de confianza (**$\ge 80\%$**), se vincula con una guía agronómica estandarizada (e.g., recomendaciones del INTA) para aplicar el insumo específico (fungicida cúprico, acaricida o erradicación de planta virosada) únicamente en el sector afectado.

### Limitaciones y Supervisión Humana Obligatoria
* **Sesgo de dominio (*Domain Shift*):** Las imágenes de *PlantVillage* fueron adquiridas en condiciones controladas de laboratorio sobre fondo neutro. En condiciones reales de campo en Luján o La Plata, la presencia de tierra, luz solar directa, sombras cruzadas o solapamiento de hojas puede degradar la precisión. Se requiere una etapa futura de calibración (*fine-tuning*) con fotografías capturadas en invernáculos locales.
* **Regla de derivación agronómica:** Toda predicción con **confianza inferior al 80%** o cuyo mapa Grad-CAM señale regiones fuera de la lámina foliar debe marcarse como *"Caso dudoso"* para inspección presencial de un ingeniero agrónomo antes de decidir cualquier aplicación química.
* **Alcance diagnóstico:** El modelo opera sobre un conjunto cerrado de 9 patologías; deficiencias nutricionales (nitrógeno, magnesio) o daños abióticos por heladas no están contemplados en las clases actuales.
