### 9.1 Validación exigente: entrenar con 1 firmante y validar con los otros 2

Con LOSO casi todas las variantes con mano fantasma llegan a 99,7–100 %, así que esa validación ya **no permite distinguir** cuál generaliza mejor. Por eso se agregó una prueba más difícil: entrenar con **una sola** persona y validar con las otras dos (3 combinaciones, 750 predicciones cada una). Se reportan la accuracy, el *log-loss* y el número de predicciones dudosas (margen < 0,3 entre las dos clases más probables).

Esta prueba mostró que la red y ExtraTrees **se equivocan en muestras distintas**: combinarlos sube la accuracy de ~95 % a ~98,7 %. Ese hallazgo define la versión 2 del ensamble.
