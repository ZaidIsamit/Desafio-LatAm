# Reporte técnico: reconocimiento de señas aisladas LSC5

**Desafío:** Reconocimiento de señas aisladas en Lengua de Señas Colombiana (LSC5), noviembre de 2026
**Entregables:** `LSC5_solucion.ipynb` (entrenamiento e inferencia reproducibles), `submission.csv` y pesos en `outputs/models/`

## 1. Resumen

Se construyó un clasificador de 5 señas (Café, Aromática, Hola, Qué necesitas, Con gusto) sobre los landmarks de MediaPipe Holistic entregados por la organización. El modelo final es un ensamble de **6 redes BiGRU con atención** (2 configuraciones × 3 semillas) sobre 516 features por fotograma. En validación **Leave-One-Signer-Out (LOSO)** con los tres firmantes públicos obtiene **100 % de accuracy y macro-F1 en los tres folds**, frente a 98,0 % del mejor baseline clásico (ExtraTrees).

El salto de calidad no vino de la arquitectura, sino de diagnosticar **por qué** fallaba la generalización entre personas y corregirlo con dos ideas: una **canonicalización de la mano dominante** y una **aumentación de "mano fantasma"**.

## 2. Datos y verificación

- 1.125 muestras de entrenamiento: firmantes M02, M03 y M04; 75 por seña y firmante; 3 vistas.
- Test: 375 muestras anónimas de un cuarto firmante.
- Todos los `.npy` tienen forma `(n_fotogramas, 1662)`, sin NaN, con 33–97 fotogramas. Los videos son 1920×1080 a 24 fps y el número de fotogramas coincide con los landmarks en todas las muestras revisadas.
- Mano no detectada = vector de ceros. La mano dominante aparece en ~50–70 % de los fotogramas.
- **Hallazgo crítico:** M02 firma con la mano izquierda y M03/M04 con la derecha. Un modelo ingenuo validado en M02 obtiene apenas 22–36 %.

## 3. Preprocesamiento (determinista, muestra por muestra)

1. Selección de 85 puntos: 7 de pose superior, 36 del rostro (línea media y 14 pares simétricos verificados empíricamente) y 2×21 de manos.
2. Coordenadas isotrópicas (x·16/9) y **marco corporal**: origen en el punto medio de los hombros y escala igual al ancho de hombros (medianas temporales de la propia muestra).
3. Interpolación lineal de huecos cortos (≤6 fotogramas) en la detección de manos; máscara de presencia por mano.
4. **Canonicalización de lateralidad:** puntaje = 2·presencia + recorrido de la muñeca + 2·altura media de cada mano. Si domina la izquierda, la muestra se refleja (x→−x con intercambio de puntos simétricos y de manos). Acierta en 1.114/1.125 muestras de entrenamiento; los 11 fallos están en las señas bimanuales.
5. Remuestreo temporal lineal a 40 fotogramas.

Ninguna transformación usa estadísticas de un conjunto de datos: se aplican igual a cada muestra de test, como parte de la inferencia.

## 4. Features y modelo

**Features (516 por fotograma, 11 grupos):**
- Pose y rostro en el marco corporal.
- Rostro local (relativo a la nariz y escalado por la distancia entre ojos).
- Posición de cada mano.
- Forma de cada mano (relativa a la muñeca y normalizada por el tamaño de la palma).
- Distancias de muñeca y yemas a nariz, boca, mentón y frente.
- Velocidades de pose y manos.
- Máscaras de presencia.

La estandarización (media y desvío) se estima **solo con los datos de entrenamiento** de cada fold.

**Arquitectura:** Dropout → Linear(516→96) → LayerNorm → GELU → BiGRU de 2 capas (64 unidades por dirección) → pooling por atención + max → Linear(5). Unos 188 mil parámetros.

**Entrenamiento:** AdamW (lr 2e-3, weight decay 0,05), OneCycle, 40 épocas, batch 32, label smoothing 0,1 y clipping de gradiente. Unos 2 minutos por modelo en CPU.

**Aumentaciones (solo entrenamiento):**
- Rotación (±12°), escala y anisotropía, traslación y ruido.
- Rotación y escala local de cada mano.
- Recorte temporal aleatorio (hasta 12 % en cada extremo).
- Pérdida simulada de detección de una mano.
- **Espejo de señas bimanuales** (Aromática, Qué necesitas) con p = 0,5, porque su lateralidad es ambigua.
- **Mano fantasma** (p = 0,3): si la mano no dominante está ausente, se inserta una mano estática (la forma de la dominante reflejada) en una posición aleatoria del torso.

**Ensamble:** promedio de probabilidades de BiGRU + mano fantasma y BiGRU + mano fantasma + mixup (α = 0,4), 3 semillas cada una.

## 5. Validación y selección de modelo

Protocolo LOSO: se entrena con 2 firmantes públicos y se valida con el tercero. Al separar por persona, las vistas simultáneas de una ejecución nunca quedan a ambos lados de la partición. La bitácora completa está en `experiments/results/`.

| Experimento (LOSO, accuracy) | M02 | M03 | M04 | Media |
|---|---|---|---|---|
| ExtraTrees sin canonicalización | 22,1 % | 96,8 % | 87,7 % | 68,9 % |
| ExtraTrees con canonicalización | 100 % | 98,7 % | 95,5 % | 98,0 % |
| BiGRU grande (192/128) | 97,9 % | 93,3 % | 92,5 % | 94,6 % |
| BiGRU pequeña + espejo bimanual | 100 % | 93,3 % | 94,1 % | 95,8 % |
| Conv1D+Transformer + mano fantasma (3 semillas) | 95,7 % | 100 % | 99,7 % | 98,5 % |
| BiGRU + mano fantasma (3 semillas) | 99,7 % | 100 % | 99,5 % | 99,7 % |
| BiGRU + mano fantasma + mixup | 100 % | 100 % | 100 % | 100 % |
| **Ensamble final** | **100 %** | **100 %** | **100 %** | **100 %** |

**Diagnóstico que motivó la mano fantasma:** los errores de la red sin esta aumentación se concentraban en *Con gusto* en una sola vista por firmante (M03-V01: 25 de 25 errores; M04-V02). En esas grabaciones la mano no dominante está visible pero casi inmóvil (desviación ≈0,02 anchos de hombro), y la red la confundía con una seña bimanual. La aumentación enseña que una mano estática no aporta información.

**Descartes justificados:**
- El Conv1D+Transformer resultó inestable entre semillas (M02: 91,7 %–97,6 %) y añadía errores al ensamble.
- Mixup sin mano fantasma no ayudó.
- Quitar las features absolutas de pose y rostro no ayudó.
- El espejo aleatorio en todas las clases rindió peor que canonicalizar.

Con 375 muestras por fold (0,27 % por muestra), diferencias menores a ~1 % no se consideraron significativas. Por eso se priorizaron la estabilidad entre semillas y la cantidad de predicciones de baja confianza.

## 6. Integridad y uso responsable

- El test se usó **exclusivamente para inferencia**, una vez fijados los modelos. No se usó para entrenar, normalizar, ajustar umbrales ni seleccionar modelos, y no se inspeccionó la distribución de sus predicciones.
- No se usaron nombres originales, metadatos ni ningún archivo que pudiera revelar etiquetas del test.
- Solo se usaron los datos oficiales; no hay datos externos ni modelos preentrenados.
- No se intentó identificar a las personas grabadas ni se redistribuyeron los datos.

## 7. Limitaciones

- 5 señas aisladas y 4 personas: un buen resultado mide el desempeño en el firmante reservado, no la generalización a toda la población.
- Las tres vistas de una ejecución están correlacionadas, así que hay menos ejecuciones independientes que videos.
- La canonicalización es heurística; si el firmante de test usa ambas manos de forma muy simétrica, la orientación puede quedar invertida (mitigado con el espejo de señas bimanuales).
- El 100 % en LOSO se obtiene sobre 1.125 muestras de 3 personas; es esperable una pequeña degradación en un firmante nuevo.

## 8. Reproducibilidad

- Python 3.14, PyTorch 2.15 (CPU), scikit-learn 1.8, NumPy 2.4; semillas fijas.
- `LSC5_solucion.ipynb` es autocontenido.
  - Con `RETRAIN=False` usa los pesos de `outputs/models/` y regenera `submission.csv` en segundos.
  - Con `RETRAIN=True` reentrena el ensamble (~15 min en CPU).
- El código fuente modular está en `lsc5/`. `train_final.py` produce el mismo resultado desde la línea de comandos y `experiments/run_loso.py` reproduce la bitácora LOSO.
