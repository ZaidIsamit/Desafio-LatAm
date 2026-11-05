# Reconocimiento de señas aisladas LSC5: solución reproducible

**Tarea:** clasificar 5 señas de la Lengua de Señas Colombiana (Café, Aromática, Hola, Qué necesitas, Con gusto) en videos de un firmante **no visto** en entrenamiento.
**Entrada utilizada:** landmarks de MediaPipe Holistic (`.npy`, 1.662 valores por fotograma) entregados por la organización.
**Modelo final:** ensamble de 6 redes neuronales recurrentes (BiGRU bidireccional con atención; 2 configuraciones × 3 semillas) sobre 516 features por fotograma.

| Validación Leave-One-Signer-Out | M02 | M03 | M04 | Media |
|---|---|---|---|---|
| Baseline ExtraTrees (estadísticos temporales) | 100 % | 98,7 % | 95,5 % | 98,0 % |
| BiGRU sin mano fantasma | 100 % | 93,3 % | 94,1 % | 95,8 % |
| BiGRU + mano fantasma (3 semillas) | 99,7 % | 100 % | 99,5 % | 99,7 % |
| **Ensamble final** | **100 %** | **100 %** | **100 %** | **100 %** |

*Con 375 muestras por fold, cada error vale 0,27 %. Un 100 % en LOSO no garantiza un 100 % en test: el firmante de test es otra persona.*

### Ideas clave
1. **Normalización al cuerpo**: origen en el punto medio de los hombros y escala = ancho de hombros, por muestra. Elimina la posición y la distancia a la cámara.
2. **Canonicalización de la mano dominante**: M02 firma con la mano izquierda y M03/M04 con la derecha. Cada muestra se refleja de forma determinista para que la mano dominante quede siempre en el mismo lado. Sin esto, validar en M02 cae a ~22–36 % de accuracy.
3. **Aumentación "mano fantasma"**: las redes aprendían el atajo "hay una segunda mano ⇒ seña bimanual", que falla cuando la mano no dominante descansa visible frente al cuerpo. Insertar en entrenamiento una mano no dominante estática eliminó esos errores (GRU: 95,8 % → 99,9 % LOSO).
4. **Espejo para señas bimanuales** (Aromática, Qué necesitas), cuya lateralidad es ambigua.

### Integridad
- El conjunto de test se usa **solo para inferencia** con modelos ya fijados.
- Ninguna estadística, umbral ni hiperparámetro se estimó con él, y tampoco se miraron sus predicciones para tomar decisiones.
- Toda la selección se hizo con validación LOSO sobre los 3 firmantes públicos.
- No se usaron archivos ni metadatos que revelen etiquetas del test.

### Cómo ejecutar
1. Ajustar las rutas en la celda de configuración.
2. Ejecutar todo. Con `RETRAIN=False` se usan los pesos de `outputs/models/`; con `RETRAIN=True` se reentrena el ensamble (~25 min en CPU).
3. El archivo de entrega se genera en `outputs/submission.csv`.
