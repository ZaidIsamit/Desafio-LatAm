# Reconocimiento de señas aisladas LSC5: solución reproducible y eficiente

**Tarea:** clasificar 5 señas de la Lengua de Señas Colombiana (Café, Aromática, Hola, Qué necesitas, Con gusto) en videos de un firmante **no visto** en entrenamiento.
**Entrada utilizada:** landmarks de MediaPipe Holistic (`.npy`, 1.662 valores por fotograma) entregados por la organización.
**Modelo final (v7):** **una sola red BiGRU de una capa con atención**, 100 % deep learning. Analiza la secuencia de 370 features por fotograma de **manos y brazos**; no usa el rostro. La mano dominante se decide con el recorrido del **centroide** de cada mano, robusto al temblor de los landmarks.

| | Valor |
|---|---|
| Validación LOSO (entrena con 2 firmantes, valida con 1) | **100 %** accuracy (0 errores en 1.125) |
| Validación por sesión (protocolo del manual de Cronos) | **100 %** (0 errores en 250) |
| Validación exigente (entrena con 1 firmante, valida con 2) | **99,66 %** de media sobre 3 semillas |
| Robustez media ante 19 perturbaciones anatómicas y de detección | **99,26 %** (v6: 98,80 %) |
| GFLOPs por muestra (batch 1, con preprocesamiento) | **0,0086** |
| Parámetros | **99.430** |
| Latencia por muestra (CPU, 1 hilo) | ~12 ms |
| Energía de entrenamiento, referencia en un Ryzen 7 3700X (CodeCarbon) | 0,0015 kWh · 0,38 g CO₂eq · 77 s |

*Cada error en LOSO vale 0,27 %. Ningún resultado de validación garantiza un % concreto en test: el firmante de test es otra persona.*

### Ideas clave
1. **Normalización al cuerpo**: origen en el punto medio de los hombros y escala = ancho de hombros, por muestra.
2. **Canonicalización de la mano dominante**: M02 firma con la mano izquierda y M03/M04 con la derecha. Cada muestra se refleja de forma determinista para que la mano dominante quede siempre en el mismo lado. Sin esto, validar en M02 cae a ~22–36 %.
3. **Aumentación "mano fantasma"**: elimina el atajo "hay una segunda mano ⇒ seña bimanual" (GRU: 95,8 % → 99,9 % LOSO).
4. **Aumentación fuerte + mixup + deformación temporal**, para generalizar entre personas.
5. **El rostro identifica a la persona, no a la seña**: quitar las features faciales sube la validación exigente de 97,7 % a 99,45 % (media de 3 semillas). Con eso, una sola red supera a todos los ensambles anteriores.
6. **Eficiencia como criterio de diseño**: se recorrió sistemáticamente la frontera precisión–costo (7 versiones y más de 60 experimentos). La red final hace 11 veces menos operaciones y tiene 11 veces menos parámetros que la primera versión, y aun así es la más precisa.
7. **Generalización a una persona nueva (v7)**: pruebas de estrés con variaciones anatómicas (largo de brazos, tamaño de manos, ancho de hombros, altura de la cabeza) y de calidad de detección (temblor, dedos mal ubicados, pérdidas de la mano). Revelaron que todos los errores bajo ruido venían de la decisión de mano dominante; usar el centroide de la mano lo corrige (con ruido: 98,4 % → 99,96 %), sin costo adicional.
8. **Análisis lingüístico y de robustez** (secciones 10.2 a 10.4):
   - qué parámetros de la seña usa el modelo (configuración, ubicación, movimiento);
   - cuánto resiste a manos no detectadas, ruido, cambios de velocidad y cámara inclinada.

### Integridad
- El conjunto de test se usa **solo para inferencia** con el modelo ya fijado.
- Ninguna estadística, umbral ni hiperparámetro se estimó con él, y tampoco se miraron sus predicciones para tomar decisiones.
- Toda la selección se hizo con los 3 firmantes públicos.
- No se usaron archivos ni metadatos que revelen etiquetas del test.

### Cómo ejecutar
1. Ajustar las rutas en la celda de configuración.
2. Ejecutar todo. Con `RETRAIN=False` se usan los pesos de `outputs/models/`; con `RETRAIN=True` se reentrena el modelo (~2 min en CPU) midiendo la energía con CodeCarbon. **Para la medición oficial de energía, ejecutar con `RETRAIN=True` en el servidor Cronos** (`sbatch cronos/job_notebook.sbatch`, ver `documentos/CRONOS.md`).
3. El archivo de entrega se genera en `outputs/submission.csv`. La entrega oficial está en `entregables/submission.csv`.
