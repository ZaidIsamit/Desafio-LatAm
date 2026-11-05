# Reporte técnico: reconocimiento de señas aisladas LSC5

**Desafío:** Reconocimiento de señas aisladas en Lengua de Señas Colombiana (LSC5), noviembre de 2026
**Entregables:** `LSC5_solucion.ipynb` (entrenamiento e inferencia reproducibles), `submission.csv` y pesos en `outputs/models/`

## 1. Resumen

Se construyó un clasificador de 5 señas (Café, Aromática, Hola, Qué necesitas, Con gusto) sobre los landmarks de MediaPipe Holistic entregados por la organización. El modelo final (v5) combina **una red BiGRU de una capa con atención** y **un ExtraTrees compacto**, cuyas probabilidades se promedian.

| Métrica | Valor |
|---|---|
| **Accuracy LOSO** (entrena con 2 firmantes, valida con 1) | **99,91 %** (1 error en 1.125; macro-F1 99,91 %) |
| **Accuracy exigente** (entrena con 1 firmante, valida con 2) | **99,16 %** de media sobre semillas (99,02 % con las semillas usadas) |
| **GFLOPs por muestra** (batch 1, incluye preprocesamiento propio) | **0,0102** |
| **Parámetros** (red 113.446 + árboles 141.357) | **254.803** |
| Latencia por muestra (CPU, 1 hilo, desde el `.npy`) | 59 ms |
| **Energía de entrenamiento** (CodeCarbon) | 0,0024 kWh · 0,63 g CO₂eq · 109 s (referencia en AMD Ryzen 7 3700X; ver §7) |

Las mejoras no vinieron de una arquitectura compleja, sino de diagnosticar **por qué** fallaba la generalización entre personas:
- canonicalización de la mano dominante;
- aumentación de "mano fantasma";
- dos familias de modelos que se equivocan en muestras distintas.

Entre configuraciones de desempeño equivalente se eligió **la más eficiente**.

## 2. Datos y verificación

- 1.125 muestras de entrenamiento: firmantes M02, M03 y M04; 75 por seña y firmante; 3 vistas.
- Test: 375 muestras anónimas de un cuarto firmante.
- Todos los `.npy` tienen forma `(n_fotogramas, 1662)`, sin NaN, con 33–97 fotogramas. Los videos son 1920×1080 a 24 fps y el número de fotogramas coincide con los landmarks.
- Mano no detectada = vector de ceros. La mano dominante aparece en ~50–70 % de los fotogramas.
- **Hallazgo crítico:** M02 firma con la mano izquierda y M03/M04 con la derecha. Un modelo ingenuo validado en M02 obtiene apenas 22–36 %.

## 3. Preprocesamiento (determinista, muestra por muestra)

1. Selección de 85 puntos: 7 de pose superior, 36 del rostro (línea media y 14 pares simétricos verificados empíricamente) y 2×21 de manos.
2. Coordenadas isotrópicas (x·16/9) y **marco corporal**: origen en el punto medio de los hombros y escala igual al ancho de hombros (medianas temporales de la propia muestra).
3. Interpolación lineal de huecos cortos (≤6 fotogramas) en la detección de manos; máscara de presencia por mano.
4. **Canonicalización de lateralidad:** puntaje = 2·presencia + recorrido de la muñeca + 2·altura media de cada mano. Si domina la izquierda, la muestra se refleja (x→−x con intercambio de puntos simétricos y de manos). Acierta en 1.114/1.125 muestras de entrenamiento; los 11 fallos están en las señas bimanuales.
5. Remuestreo temporal lineal a 40 fotogramas (30 para el resumen tabular).

Ninguna transformación usa estadísticas de un conjunto de datos: se aplican igual a cada muestra de test, como parte de la inferencia.

## 4. Features y modelos

**Features por fotograma:**
- Pose y rostro en el marco corporal.
- Rostro local (relativo a la nariz y escalado por la distancia entre ojos).
- Posición de cada mano.
- Forma de cada mano (relativa a la muñeca y normalizada por el tamaño de la palma).
- Distancias de muñeca y yemas a nariz, boca, mentón y frente.
- Velocidades de pose y manos.
- Máscaras de presencia.
- **Solo en el ExtraTrees:** ángulos de flexión de cada articulación de los dedos, apertura entre dedos y normal de la palma (22 por mano).

En total son 516 features por fotograma para la red y 560 para el ExtraTrees. La estandarización se estima **solo con los datos de entrenamiento**.

**Miembro 1: BiGRU (deep learning).**
- Arquitectura: Dropout → Linear(516→96) → LayerNorm → GELU → BiGRU de **1 capa** (64 unidades por dirección) → pooling por atención + max → Linear(5). Tiene 113.446 parámetros.
- Entrenamiento: AdamW (lr 2e-3, weight decay 0,05), OneCycle, 40 épocas, batch 32, label smoothing 0,1 y **mixup** (α = 0,4).
- Aumentaciones (solo entrenamiento, intensidad ×1,5):
  - rotación, escala, anisotropía, traslación y ruido;
  - rotación y escala local de cada mano;
  - recorte temporal y **deformación temporal** no lineal;
  - pérdida simulada de detección de una mano;
  - **espejo de señas bimanuales** (Aromática, Qué necesitas) con p = 0,5;
  - **mano fantasma** (p = 0,3): si la mano no dominante está ausente, se inserta una mano estática en una posición aleatoria del torso.

**Miembro 2: ExtraTrees compacto.**
- 200 árboles, max_features = 0,1 y min_samples_leaf = 2.
- Entrada: media, desvío, mínimo, máximo y media en 3 tramos temporales de cada feature (3.920 valores).
- Se entrena con las 1.125 muestras **más 4 copias aumentadas** de cada una, con las mismas aumentaciones que la red.

**Decisión:** promedio de las probabilidades de los dos miembros y elección de la clase de mayor probabilidad. No hay umbrales.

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
| **v5 (final)** | **1 BiGRU (1 capa) + 1 ExtraTrees compacto** | **99,2 %*** | **99,9 %** | **0,010** | **0,25 M** |

\* Media sobre las 9 combinaciones de semillas (red × árboles).

**Selección por eficiencia.** Se evaluaron todas las combinaciones de semillas:

| Combinación (con ExtraTrees compacto) | Exigente (media) | GFLOPs |
|---|---|---|
| 3 BiGRU de 2 capas + 3 ExtraTrees | 99,1 % | 0,047 |
| 1 BiGRU de 2 capas + 1 ExtraTrees | 99,0 % | 0,016 |
| **1 BiGRU de 1 capa + 1 ExtraTrees** | **99,2 %** | **0,010** |
| 1 BiGRU unidireccional + 1 ExtraTrees | 99,0 % | 0,0097 |
| 1 BiGRU de 1 capa con 30 pasos + 1 ExtraTrees | 99,0 % | 0,0079 |

- Usar varias semillas no mejora de forma significativa (<0,1 punto, ≈2 muestras), así que se eligió 1 + 1.
- La BiGRU de **una** capa es a la vez más precisa y 39 % más barata que la de dos.
- Las variantes aún más baratas (unidireccional, 30 pasos temporales, 64/32 unidades, ExtraTrees de 100 árboles) pierden 0,1–0,4 puntos. Como la accuracy es el primer criterio, se descartaron.

**Diagnóstico que motivó la mano fantasma:** sin esta aumentación, los errores de la red se concentraban en *Con gusto* en una sola vista por firmante (M03-V01: 25 de 25 errores). En esas grabaciones la mano no dominante está visible pero casi inmóvil, y la red la confundía con una seña bimanual.

**Descartes justificados** (detalle en el notebook):
- Conv1D+Transformer, inestable entre semillas.
- TCN.
- Espejo aleatorio en todas las clases.
- Quitar las features absolutas.
- Test-time augmentation.
- Regresión logística.
- 60 épocas o aumentación ×2,0: mejoran la red sola, pero no el ensamble.

## 6. Eficiencia (criterios de desempate)

- **GFLOPs por muestra = 0,0102** (batch 1). Conteo analítico, verificado contra `torch.utils.flop_counter`, con 1 multiplicación-suma = 2 FLOPs:

  | Componente | MFLOPs |
  |---|---|
  | BiGRU (capas lineales, compuertas y atención) | 9,0 |
  | Cálculo de features (estimación conservadora) | 0,4 |
  | Preprocesamiento propio | 0,4 |
  | ExtraTrees (~1.900 comparaciones + resumen) | 0,4 |

  No incluye la extracción con MediaPipe, porque los landmarks los entregó la organización.
- **Parámetros = 254.803:**
  - red: 113.446;
  - árboles: 141.357 (umbral e índice de feature por nodo interno, 5 probabilidades por hoja).
- **Latencia:** 59 ms por muestra en CPU con un solo hilo, desde el `.npy` crudo hasta la predicción.

## 7. Energía de entrenamiento (CodeCarbon)

El entrenamiento completo (`fit_members(..., track_energy=True)`) se mide con CodeCarbon (`OfflineEmissionsTracker`, país COL). Se guardan `outputs/models/energy.json` y `emissions.csv`.

- **Medición de referencia** (AMD Ryzen 7 3700X, solo CPU): **0,0024 kWh**, **0,63 g CO₂eq**, 109 s.
- **Medición oficial en el clúster UNAB:** *[completar tras ejecutar el notebook con `RETRAIN=True` en el clúster: kWh, g CO₂eq, duración y hardware]*.

## 8. Integridad y uso responsable

- El test se usó **exclusivamente para inferencia**, una vez fijados los modelos. No se usó para entrenar, normalizar, ajustar umbrales ni seleccionar modelos, y no se inspeccionó la distribución de sus predicciones.
- No se usaron nombres originales, metadatos ni ningún archivo que pudiera revelar etiquetas del test.
- Solo se usaron los datos oficiales; no hay datos externos ni modelos preentrenados.
- No se intentó identificar a las personas grabadas ni se redistribuyeron los datos: el repositorio de código excluye la carpeta del dataset.

## 9. Limitaciones

- 5 señas aisladas y 4 personas: un buen resultado mide el desempeño en el firmante reservado, no la generalización a toda la población.
- Las tres vistas de una ejecución están correlacionadas, así que hay menos ejecuciones independientes que videos.
- La canonicalización es heurística; con un firmante que use ambas manos de forma muy simétrica, la orientación puede quedar invertida (mitigado con el espejo de señas bimanuales).
- Al usar un solo modelo de cada tipo, el desempeño varía algo más entre semillas (exigente: 98,8–99,5 %) que con el ensamble de 3 + 3. Es el costo asumido a cambio de 4,7 veces menos GFLOPs.

## 10. Reproducibilidad

- Python 3.14, PyTorch 2.15 (CPU), scikit-learn 1.8, NumPy 2.4, CodeCarbon 3.3; semillas fijas. Reentrenar en la misma CPU reproduce exactamente los mismos pesos (verificado).
- `LSC5_solucion.ipynb` es autocontenido.
  - Con `RETRAIN=False` usa los pesos de `outputs/models/`.
  - Con `RETRAIN=True` reentrena (~2 min en CPU) midiendo la energía.
- El código fuente está en `lsc5/`.
  - `train_final.py` produce el mismo resultado desde la línea de comandos.
  - `experiments/` contiene ambas validaciones y la bitácora completa.
  - Las versiones anteriores quedan en `outputs/v1` a `v4`.
