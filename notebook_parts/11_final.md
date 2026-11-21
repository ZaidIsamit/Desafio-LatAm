## 10. Entrenamiento final e inferencia sobre el conjunto de evaluación

Una vez fijada la configuración mediante las validaciones anteriores, el modelo final se entrena con los tres participantes disponibles, es decir, con los 1.125 videos de entrenamiento, y sus pesos se guardan en la carpeta outputs/models. Si la bandera RETRAIN está desactivada y los pesos ya existen, la celda los reutiliza sin volver a entrenar.

Luego se realiza la inferencia sobre el conjunto de evaluación, una única vez. Cada uno de sus 375 videos pasa por exactamente la misma transformación determinista utilizada en el entrenamiento, que incluye la normalización respecto del cuerpo y la canonicalización de la mano dominante mediante el centroide de la mano, y luego por el modelo ya fijado. No se estima ninguna estadística con estos datos ni se adapta el modelo a ellos. El archivo de predicciones resultante se valida contra la plantilla oficial antes de guardarse.

Cabe señalar que el modelo reentrenado en el servidor Cronos produjo predicciones idénticas, en las 375 muestras, a las del modelo entrenado en un computador personal, a pesar de que sus pesos difieren levemente por las diferencias numéricas entre procesadores. Esta coincidencia indica que la predicción entregada es estable y no depende de detalles del entorno de ejecución.
