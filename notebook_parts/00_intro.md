# Reconocimiento de señas aisladas LSC5: solución reproducible y eficiente

**Tarea:** clasificar 5 señas de la Lengua de Señas Colombiana (Café, Aromática, Hola, Qué necesitas, Con gusto) en videos de un firmante **no visto** en entrenamiento.
**Entrada utilizada:** landmarks de MediaPipe Holistic (`.npy`, 1.662 valores por fotograma) entregados por la organización.
**Modelo final (v5):**
- **1 red BiGRU de una capa con atención** (deep learning), que analiza la secuencia de 516 features por fotograma.
- **1 ExtraTrees compacto**, que analiza estadísticos temporales de 560 features por fotograma.
- Se promedian las probabilidades de ambos.

| | Valor |
|---|---|
| Validación LOSO (entrena con 2 firmantes, valida con 1) | **99,9 %** accuracy (1 error en 1.125) |
| Validación exigente (entrena con 1 firmante, valida con 2) | **99,2 %** accuracy de media sobre semillas (99,0 % con las semillas usadas) |
| GFLOPs por muestra (batch 1, con preprocesamiento) | **0,010** |
| Parámetros (red + árboles) | **0,25 M** |
| Latencia por muestra (CPU, 1 hilo) | ~60 ms |
| Energía de entrenamiento, referencia en un Ryzen 7 3700X (CodeCarbon) | 0,0024 kWh · 0,63 g CO₂eq · 109 s |

*Cada error en LOSO vale 0,27 %. Ningún resultado de validación garantiza un % concreto en test: el firmante de test es otra persona.*

### Ideas clave
1. **Normalización al cuerpo**: origen en el punto medio de los hombros y escala = ancho de hombros, por muestra.
2. **Canonicalización de la mano dominante**: M02 firma con la mano izquierda y M03/M04 con la derecha. Cada muestra se refleja de forma determinista para que la mano dominante quede siempre en el mismo lado. Sin esto, validar en M02 cae a ~22–36 %.
3. **Aumentación "mano fantasma"**: elimina el atajo "hay una segunda mano ⇒ seña bimanual" (GRU: 95,8 % → 99,9 % LOSO).
4. **Aumentación fuerte + mixup + deformación temporal** en la red, y **copias aumentadas** para entrenar ExtraTrees.
5. **Dos familias de modelos complementarias**: la red y los árboles se equivocan en muestras distintas, así que juntos corrigen errores de ambos.
6. **Eficiencia como criterio de diseño**: entre configuraciones con desempeño equivalente se eligió la más liviana. La v5 hace 4,7 veces menos operaciones y tiene 11 veces menos parámetros que la v3 (3 GRU + 3 ExtraTrees). Una BiGRU de **una** capa resultó mejor que la de dos (99,16 % contra 99,00 % de media) con 39 % menos cómputo.

### Integridad
- El conjunto de test se usa **solo para inferencia** con modelos ya fijados.
- Ninguna estadística, umbral ni hiperparámetro se estimó con él, y tampoco se miraron sus predicciones para tomar decisiones.
- Toda la selección se hizo con los 3 firmantes públicos.
- No se usaron archivos ni metadatos que revelen etiquetas del test.

### Cómo ejecutar
1. Ajustar las rutas en la celda de configuración.
2. Ejecutar todo. Con `RETRAIN=False` se usan los pesos de `outputs/models/`; con `RETRAIN=True` se reentrena el modelo (~2 min en CPU) midiendo la energía con CodeCarbon. **Para la medición oficial de energía, ejecutar con `RETRAIN=True` en el clúster UNAB.**
3. El archivo de entrega se genera en `outputs/submission.csv`.
