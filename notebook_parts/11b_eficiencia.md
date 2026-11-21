## 10.1 Eficiencia: GFLOPs, parámetros y energía (criterios de desempate)

Las bases desempatan (diferencia ≤ 0,5 puntos) por **menos GFLOPs por muestra** en inferencia con batch 1, incluido el preprocesamiento propio, y luego por **menos parámetros**. El reporte debe incluir además la **energía de entrenamiento medida con CodeCarbon**.

- **GFLOPs:** conteo analítico (1 multiplicación-suma = 2 FLOPs) de todas las capas de la red, verificado contra `torch.utils.flop_counter`. Incluye una estimación conservadora del preprocesamiento y del cálculo de features, más una comparación por nodo recorrido en los árboles. No incluye la extracción con MediaPipe, porque los landmarks los entregó la organización.
- **Parámetros:** pesos de la red + parámetros de los árboles (umbral e índice de feature por nodo interno, 5 probabilidades por hoja).
- **Energía:** `fit_members(..., track_energy=True)` usa CodeCarbon (`OfflineEmissionsTracker`, país COL) y guarda `energy.json` y `emissions.csv` junto a los pesos. **La cifra oficial se obtuvo en el servidor Cronos** (2× Intel Xeon Gold 6138, trabajo Slurm de 4 núcleos, CodeCarbon en modo `process`): 0,00318 kWh y 0,83 g CO₂eq en 88 s con `train_final.py`. La ejecución de este notebook con `RETRAIN=True` en el mismo servidor midió 0,00292 kWh en 81 s.
