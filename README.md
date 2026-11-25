# LSC5: reconocimiento de señas aisladas de la Lengua de Señas Colombiana

**Autores:** Zaid Ignacio Isamit Alvial e Iván Mandiola González, Universidad Andrés Bello

Clasificador de 5 señas (Café, Aromática, Hola, Qué necesitas, Con gusto) a partir de landmarks de MediaPipe Holistic, diseñado para **generalizar a una persona que no aparece en el entrenamiento**. LatAm AI Challenge, noviembre de 2026.

## Resultados

Modelo final **v7**. Las validaciones, la energía y la entrega se obtuvieron en el propio servidor Cronos.

| Métrica | Valor |
|---|---|
| **Accuracy LOSO** (entrena con 2 personas, valida con la 3.ª) | **100 %** (0 errores en 1.125) |
| **Accuracy por sesión** (protocolo del manual de Cronos) | **100 %** (0 errores en 250; referencia del manual ≈ 82 %) |
| **Accuracy exigente** (entrena con **1** persona, valida con las otras 2) | **99,66 %** de media sobre 3 semillas |
| **Robustez** ante 19 perturbaciones anatómicas y de detección | **99,26 %** de media (con ruido en los puntos: 99,96 %) |
| GFLOPs por muestra | **0,0086** (incluye preprocesamiento y features) |
| Parámetros | **99.430** |
| Latencia | 12 ms por muestra (CPU, 1 hilo, desde el `.npy`) |
| Energía de entrenamiento (CodeCarbon) | **0,00318 kWh** · 0,83 g CO₂eq · 88 s en Cronos (2× Xeon Gold 6138, 4 núcleos); referencia en un Ryzen 7 3700X: 0,0015 kWh |

Modelo: **una BiGRU de 1 capa con atención**, que usa manos y brazos y **no usa el rostro**.

## Qué hace la diferencia

Las cifras no salen de una red grande. Salen de diagnosticar por qué un modelo falla con una persona nueva y de corregir cada causa:

1. **Lateralidad.** M02 firma con la mano izquierda. Cada muestra se refleja para que la mano dominante quede siempre a la derecha, según un puntaje con los puntos de la propia mano (presencia, recorrido y altura). Sin esto, validar en M02 da 22–36 %.
2. **"Mano fantasma".** Es una aumentación que evita que el modelo use "¿aparece la segunda mano?" como atajo para reconocer las señas bimanuales.
3. **Sin rostro.** La geometría facial identifica a la persona, no a la seña. Al quitarla, la validación exigente mejora en las 3 semillas, de 97,7 % a 99,45 %.
4. **Aumentaciones pensadas para una persona nueva:** espejo de las señas bimanuales, mixup y deformación temporal, entre otras.
5. **Frontera precisión–costo.** Se recorrieron 7 versiones y más de 60 experimentos. La versión final usa 11 veces menos operaciones y parámetros que la primera y es más precisa.
6. **Pruebas de estrés con otra persona (v7).** Se probaron brazos, manos, hombros y cabeza de otras proporciones, y detecciones degradadas como con mala iluminación (temblor, dedos mal ubicados, pérdidas de la mano). Con v6, todos los errores bajo ruido venían de la regla de mano dominante, porque el temblor inflaba el recorrido de la muñeca. v7 mide el recorrido del **centroide de la mano**: con ruido pasa de 98,4 % a 99,96 %, con la misma red y el mismo costo.

El razonamiento completo, el análisis de los parámetros de la seña (configuración, ubicación, movimiento) y las pruebas de robustez están en el informe técnico ([PDF](entregables/REPORTE_TECNICO.pdf), [fuente](documentos/REPORTE_TECNICO.md)).

## Estructura

```
entregables/                    lo que se entrega
  submission.csv                  predicciones del test (idénticas en local y en Cronos)
  LSC5_solucion_cronos.ipynb      notebook de entrega ejecutado en el servidor Cronos
  REPORTE_TECNICO.pdf             informe técnico
documentos/                     documentación
  REPORTE_TECNICO.md              fuente del informe (make_pdf.py genera el PDF)
  CRONOS.md                       paso a paso para entrenar y validar en el servidor Cronos
  RESULTADOS_NOCHE.md             bitácora histórica de las versiones 2 a 6
  figuras/                        figuras del notebook
pruebas/                        evidencia y verificación
  tests/                          pruebas automáticas (no requieren el dataset)
  experimentos/                   validaciones, barrido de variantes, pruebas de estrés y bitácora
  resultados_cronos/              entrenamiento, energía y validaciones ejecutados en Cronos
  resultados_locales/             validaciones de v6, v6 con 2 semillas y v7 en el entorno de Cronos

LSC5_solucion.ipynb             notebook ejecutable (generado desde lsc5/ y notebook_parts/)
train_final.py                  entrena el modelo final y genera submission.csv (energía, GFLOPs y latencia)
validate_cronos.py              validación por sesión (protocolo del manual de Cronos) y LOSO
predecir.py                     inferencia con los pesos guardados (carpeta o un solo .npy)
lsc5/                           código: datos, features, modelos, entrenamiento, eficiencia, análisis
cronos/                         trabajos Slurm, preparación y empaquetado para el servidor
outputs/models/                 pesos del modelo final v7 (outputs/v1..v6: versiones anteriores)
```

## Instalación

Python 3.10 o superior. Se probó con 3.10 (el entorno de Cronos) y con 3.14.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Para reproducir las versiones exactas de Cronos: `pip install -r requirements.txt -c cronos/constraints.txt`.

## Datos

El corpus LSC5 lo entrega la organización y **no está en este repositorio**. Descomprímelo en `Dataset/` o indica la ruta con `LSC5_DATA=/ruta`. El código encuentra solo `landmarks/sign_01..05` y `submission_template.csv`. Solo se usan los landmarks (`.npy` de forma `(fotogramas, 1662)`), no los videos.

## Uso

```bash
# Predecir con los pesos entregados (formato y orden de la competencia, validado)
python predecir.py Dataset/test/landmarks --plantilla Dataset/test/submission_template.csv --salida submission.csv

# Un solo archivo, con la probabilidad de cada seña
python predecir.py clip.npy --prob

# Reentrenar desde cero (~2 min en CPU), midiendo la energía con CodeCarbon
python train_final.py

# Validar (por sesión y LOSO), con reporte por clase y matriz de confusión
python validate_cronos.py
```

En el notebook, `RETRAIN=False` usa los pesos guardados y `RETRAIN=True` reentrena. En el servidor Cronos (solo CPU, Slurm), sigue [documentos/CRONOS.md](documentos/CRONOS.md).

## Reproducibilidad y pruebas

- **Reproducción exacta.** Con las versiones de Cronos (Python 3.10, PyTorch 2.4.1) y la misma CPU, reentrenar desde el notebook (`LSC5_RETRAIN=1`) reproduce **bit a bit** los pesos de `outputs/models/` y la misma `entregables/submission.csv`. Con otra CPU o versión de PyTorch los pesos varían levemente; el procedimiento y la semilla son los mismos.
- **Pruebas automáticas**, que no requieren el dataset:

  ```bash
  python -m pytest -q pruebas/tests
  ```

  Comprueban, entre otras cosas, que un firmante zurdo y uno diestro que hacen la misma seña producen exactamente las mismas features, que la regla de mano dominante resiste temblor fuerte, el costo informado (99.430 parámetros, 8,19 MFLOPs de red), que el entrenamiento es determinista y que la validación de la entrega rechaza archivos mal formados.

## Integridad

- El test se usa **solo para inferencia**, con el modelo ya fijado. No se usa para entrenar, normalizar, ajustar umbrales ni elegir modelos.
- Todo el preprocesamiento es determinista y se aplica muestra por muestra. La estandarización se estima solo con el entrenamiento.
- La selección de modelos usa únicamente las validaciones LOSO y exigente sobre los 3 participantes de entrenamiento, con reglas de decisión escritas antes de ver los resultados.
- No se usan datos externos ni modelos preentrenados, y no se redistribuyen los datos.

## Limitaciones

Son 5 señas y 4 personas. Un buen resultado mide el desempeño en la persona reservada, no en toda la población. El par más difícil es **Con gusto ↔ Qué necesitas**. Prescindir del rostro es válido para estas 5 señas, pero no para un vocabulario mayor de LSC. Más detalle en el reporte, §14.
