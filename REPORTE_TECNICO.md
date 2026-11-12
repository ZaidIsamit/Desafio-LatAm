# Reporte técnico: reconocimiento de señas aisladas LSC5

**Desafío:** Reconocimiento de señas aisladas en Lengua de Señas Colombiana (LSC5), noviembre de 2026
**Entregables:** `LSC5_solucion.ipynb` (entrenamiento e inferencia reproducibles), `submission.csv` y pesos en `outputs/models/`

## 1. Resumen

Se construyó un clasificador de 5 señas (Café, Aromática, Hola, Qué necesitas, Con gusto) sobre los landmarks de MediaPipe Holistic entregados por la organización. El modelo final es **una sola red BiGRU de una capa con atención** (deep learning) que analiza **manos y brazos**; no usa el rostro.

| Métrica | Valor |
|---|---|
| **Accuracy LOSO** (entrena con 2 firmantes, valida con 1) | **99,91 %** (1 error en 1.125; macro-F1 99,91 %) |
| **Accuracy exigente** (entrena con 1 firmante, valida con 2) | **99,82 %** con la semilla usada; 99,45 % de media sobre 3 semillas |
| **GFLOPs por muestra** (batch 1, incluye preprocesamiento propio) | **0,0086** |
| **Parámetros** | **99.430** |
| Latencia por muestra (CPU, 1 hilo, desde el `.npy`) | 12 ms |
| **Energía de entrenamiento** (CodeCarbon) | 0,0024 kWh · 0,61 g CO₂eq · 104 s (referencia en AMD Ryzen 7 3700X; ver §7) |

Las mejoras no vinieron de una arquitectura compleja, sino de **diagnosticar por qué fallaba la generalización entre personas** y corregir cada causa:
1. **Lateralidad:** un firmante es zurdo, así que la mano dominante se canonicaliza.
2. **Atajo de la segunda mano:** se corrige con la aumentación "mano fantasma".
3. **Identidad facial:** las features del rostro identifican a la persona, no a la seña, así que se eliminan.

En paralelo se recorrió de forma sistemática la frontera precisión–costo: 6 versiones y más de 40 experimentos.

![Precisión vs. costo por versión](figures/pareto.png)

## 2. Datos y verificación

- 1.125 muestras de entrenamiento: firmantes M02, M03 y M04; 75 por seña y firmante; 3 vistas.
- Test: 375 muestras anónimas de un cuarto firmante.
- Todos los `.npy` tienen forma `(n_fotogramas, 1662)`, sin NaN, con 33–97 fotogramas. Los videos son 1920×1080 a 24 fps y el número de fotogramas coincide con los landmarks.
- **Hallazgo:** M02 firma con la mano izquierda y M03/M04 con la derecha. Un modelo ingenuo validado en M02 obtiene apenas 22–36 %.

## 3. Preprocesamiento (determinista, muestra por muestra)

1. Selección de 85 puntos: 7 de pose superior, 36 del rostro y 2×21 de manos.
2. Coordenadas isotrópicas (x·16/9) y **marco corporal**: origen en el punto medio de los hombros y escala igual al ancho de hombros (medianas temporales de la propia muestra).
3. Interpolación de huecos cortos (≤6 fotogramas) en la detección de manos; máscara de presencia por mano.
4. **Canonicalización de lateralidad:** puntaje = 2·presencia + recorrido de la muñeca + 2·altura media de cada mano. Si domina la izquierda, la muestra se refleja (x→−x con intercambio de puntos simétricos y de manos). Acierta en 1.114/1.125 muestras de entrenamiento; los fallos están en señas bimanuales.
5. Remuestreo temporal lineal a 40 fotogramas.

Ninguna transformación usa estadísticas de un conjunto de datos: se aplican igual a cada muestra de test, como parte de la inferencia.

![Canonicalización de la mano dominante y aumentación «mano fantasma»](figures/canonicalizacion.png)

## 4. Modelo

**Features por fotograma (370):**
- Pose superior y posición de cada mano en el marco corporal.
- Forma de cada mano (relativa a la muñeca y normalizada por el tamaño de la palma).
- Distancias de muñeca y yemas a nariz, boca, mentón y frente.
- Velocidades de pose y manos.

La estandarización se estima **solo con los datos de entrenamiento**.

**Arquitectura:** Dropout → Linear(370→96) → LayerNorm → GELU → BiGRU de 1 capa (64 unidades por dirección) → pooling por atención + max → Linear(5). Tiene 99.430 parámetros.

**Entrenamiento:** AdamW (lr 2e-3, weight decay 0,05), OneCycle, 40 épocas, batch 32, label smoothing 0,1 y **mixup** (α = 0,4).

**Aumentaciones** (solo entrenamiento, intensidad ×1,5):
- rotación, escala, anisotropía, traslación y ruido;
- rotación y escala local de cada mano;
- recorte y **deformación temporal** no lineal;
- pérdida simulada de detección de una mano;
- **espejo de las señas bimanuales** (Aromática, Qué necesitas) con p = 0,5;
- **mano fantasma** (p = 0,3): si la mano no dominante está ausente, se inserta una mano estática en el torso, para que el modelo no use "hay una segunda mano" como atajo.

**Decisión:** la clase con mayor probabilidad. No hay umbrales.

## 5. Validación y selección de modelo

**Protocolo 1: LOSO**, la recomendación del manual. Se entrena con 2 firmantes y se valida con el tercero. Las vistas simultáneas de una ejecución nunca quedan a ambos lados de la partición.

**Protocolo 2: exigente.** Se entrena con **un solo** firmante y se valida con los otros dos. Se introdujo porque varias variantes llegan a 99,7–100 % en LOSO y esa validación ya no las distingue (cada error vale 0,27 %).

| Versión | Composición | Exigente | LOSO | GFLOPs | Parámetros |
|---|---|---|---|---|---|
| Baseline | ExtraTrees sin canonicalización | — | 68,9 % | — | — |
| Baseline | ExtraTrees con canonicalización | 93,6 % | 98,0 % | <0,001 | — |
| v1 | 6 BiGRU con mano fantasma | 95,2 % | 100 % | 0,093 | 1,13 M |
| v2 | 3 BiGRU + 3 ExtraTrees | 98,7 % | 99,8 % | 0,048 | 1,20 M |
| v3 | 3 BiGRU fuertes + 3 ExtraTrees aumentados | 99,1 % | 99,9 % | 0,048 | 2,83 M |
| v4 | 1 BiGRU (2 capas) + 1 ExtraTrees compacto | 99,0 %* | 99,9 % | 0,016 | 0,33 M |
| v5 | 1 BiGRU (1 capa) + 1 ExtraTrees compacto | 99,2 %* | 99,9 % | 0,010 | 0,25 M |
| **v6 (final)** | **1 BiGRU (1 capa) sin rostro** | **99,45 %*** | **99,9 %** | **0,0086** | **0,10 M** |

\* Media sobre semillas.

**Hallazgo central: el rostro identifica a la persona, no a la seña.**
- La misma red, sin las features del rostro, mejora en la validación exigente en **las 3 semillas**: de 97,7 % a 99,45 % de media.
- Con solo 3 firmantes, la geometría facial (propia de cada persona) le permitía al modelo memorizar quién firmaba.
- Sin ella, una sola red supera a todos los ensambles anteriores y se elimina el modelo de árboles (−61 % de parámetros).

![Con vs. sin rostro](figures/rostro.png)

**Otros descartes, con evidencia** (detalle en el notebook):
- Conv1D+Transformer (inestable entre semillas).
- TCN.
- GRU unidireccional, de 30 o 24 pasos o más angosta: más baratas, pero pierden 0,2–0,6 puntos.
- Test-time augmentation.
- Regresión logística.
- ExtraTrees junto a la GRU sin rostro: no mejora.

![Matriz de confusión LOSO](figures/confusion_loso.png)

## 6. Eficiencia (criterios de desempate)

- **GFLOPs por muestra = 0,0086** (batch 1). Conteo analítico, verificado contra `torch.utils.flop_counter`, con 1 multiplicación-suma = 2 FLOPs:

  | Componente | MFLOPs |
  |---|---|
  | BiGRU (proyección, compuertas, atención y cabeza) | 7,9 |
  | Cálculo de features (estimación conservadora) | 0,3 |
  | Preprocesamiento propio | 0,4 |

  No incluye la extracción con MediaPipe, porque los landmarks los entregó la organización.
- **Parámetros = 99.430.**
- **Latencia:** 12 ms por muestra en CPU con un solo hilo, desde el `.npy` crudo hasta la predicción.
- **Resultado:** frente a la primera versión, **11 veces menos operaciones y 11 veces menos parámetros**, con mayor precisión.

## 7. Energía de entrenamiento (CodeCarbon)

El entrenamiento completo (`fit_members(..., track_energy=True)`) se mide con CodeCarbon (`OfflineEmissionsTracker`, país COL). Se guardan `outputs/models/energy.json` y `emissions.csv`.

- **Medición de referencia** (AMD Ryzen 7 3700X, solo CPU): **0,0024 kWh**, **0,61 g CO₂eq**, 104 s.
- **Medición oficial en el clúster UNAB:** *[completar tras ejecutar el notebook con `RETRAIN=True` en el clúster: kWh, g CO₂eq, duración y hardware]*.

## 8. ¿Qué aprendió el modelo? Parámetros de la seña y robustez

**Parámetros fonológicos.** Las lenguas de señas se describen por configuración, orientación, ubicación, movimiento y rasgos no manuales. Con los modelos LOSO, sobre el firmante no visto, se desordenan entre videos las features de cada parámetro y se mide la caída de acierto:
- La **configuración** de la mano es el parámetro principal (45 puntos en promedio).
- **Hola** se reconoce sobre todo por su **ubicación** junto a la frente (56 puntos).
- El **movimiento** pesa sobre todo en **Aromática**.

Es coherente con la descripción lingüística de estas señas.

![Parámetros de la seña](figures/parametros_lsc.png)

**Robustez.** Se perturban los landmarks crudos del firmante no visto (LOSO):

| Condición | Accuracy |
|---|---|
| 50 % de detecciones de mano perdidas | **99,5 %** |
| Cámara inclinada 20° | **99,6 %** |
| Velocidad de ejecución ×0,5 a ×2 | **99,7–100 %** |
| Ruido de 1–2 % del ancho de imagen en cada punto | 97,6 % |

![Robustez](figures/robustez.png)

## 9. Integridad y uso responsable

- El test se usó **exclusivamente para inferencia**, una vez fijado el modelo. No se usó para entrenar, normalizar, ajustar umbrales ni seleccionar modelos, y no se inspeccionó la distribución de sus predicciones.
- No se usaron nombres originales, metadatos ni ningún archivo que pudiera revelar etiquetas del test.
- Solo se usaron los datos oficiales; no hay datos externos ni modelos preentrenados. Las figuras muestran únicamente esqueletos de manos y brazos, sin rostro.
- No se intentó identificar a las personas grabadas ni se redistribuyeron los datos: el repositorio de código excluye la carpeta del dataset.

## 10. Limitaciones

- 5 señas aisladas y 4 personas: un buen resultado mide el desempeño en el firmante reservado, no la generalización a toda la población.
- Las tres vistas de una ejecución están correlacionadas, así que hay menos ejecuciones independientes que videos.
- **Prescindir del rostro es válido para estas 5 señas**, cuyos rasgos no manuales aportan poco. En un vocabulario mayor de LSC, la expresión facial es gramaticalmente relevante y habría que modelarla con features normalizadas por persona.
- La canonicalización es heurística; con un firmante que use ambas manos de forma muy simétrica, la orientación puede quedar invertida (mitigado con el espejo de señas bimanuales).
- Un único modelo varía algo entre semillas (exigente: 99,0–99,8 %).

## 11. Reproducibilidad

- Python 3.14, PyTorch 2.15 (CPU), scikit-learn 1.8, NumPy 2.4, CodeCarbon 3.3; semillas fijas. Reentrenar en la misma CPU reproduce exactamente los mismos pesos (verificado).
- `LSC5_solucion.ipynb` es autocontenido.
  - Con `RETRAIN=False` usa los pesos de `outputs/models/`.
  - Con `RETRAIN=True` reentrena (~2 min en CPU) midiendo la energía.
- El código fuente está en `lsc5/`.
  - `train_final.py` produce el mismo resultado desde la línea de comandos.
  - `experiments/` contiene ambas validaciones, el análisis y la bitácora completa.
  - Las versiones anteriores quedan en `outputs/v1` a `v5`.
