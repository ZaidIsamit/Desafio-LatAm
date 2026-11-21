## 9. Validación Leave-One-Signer-Out (LOSO)

Siguiendo la recomendación del manual, cada experimento se entrena con 2 firmantes públicos y se valida en el tercero (3 folds: M02, M03, M04). Al separar por firmante, las tres vistas simultáneas de una misma ejecución quedan siempre del mismo lado de la partición, de modo que **no hay fuga entre vistas**. Toda decisión de modelado (features, aumentaciones, arquitectura, ensamble) se tomó **únicamente** con estas métricas; el test no participó en ninguna decisión.

La tabla resume la bitácora completa de experimentos (`pruebas/experimentos/results/*.json`, generados con `pruebas/experimentos/run_loso.py`).
