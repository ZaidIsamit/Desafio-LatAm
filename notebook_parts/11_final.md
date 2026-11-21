## 10. Entrenamiento final e inferencia sobre test

Con la configuración ya fijada, el modelo final (una BiGRU) se reentrena con **los tres firmantes públicos** (1.125 muestras) y se guardan los pesos en `outputs/models/`. Luego se ejecuta inferencia **una sola vez** sobre el test: cada muestra pasa por la misma transformación determinista (normalización + canonicalización de la mano dominante por centroide) y por el modelo ya fijado. No se estima ninguna estadística con el test ni se adapta nada a él.
