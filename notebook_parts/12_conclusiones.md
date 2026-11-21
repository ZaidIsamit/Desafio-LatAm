## 11. Conclusiones y limitaciones

**Evolución del modelo (todo medido sin usar el test):**

| Versión | Composición | Validación exigente | LOSO | GFLOPs/muestra | Parámetros |
|---|---|---|---|---|---|
| v1 | 6 BiGRU | 95,2 % | 100 % | 0,093 | 1,13 M |
| v2 | 3 BiGRU + 3 ExtraTrees | 98,7 % | 99,8 % | 0,048 | 1,20 M |
| v3 | 3 BiGRU fuertes + 3 ExtraTrees aumentados | 99,1 % | 99,9 % | 0,048 | 2,83 M |
| v4 | 1 BiGRU (2 capas) + 1 ExtraTrees compacto | 99,0 %* | 99,9 % | 0,016 | 0,33 M |
| v5 | 1 BiGRU (1 capa) + 1 ExtraTrees compacto | 99,2 %* | 99,9 % | 0,010 | 0,25 M |
| v6 | 1 BiGRU (1 capa) sin rostro | 99,45 %* | 99,9 % | 0,0086 | 0,10 M |
| **v7 (final)** | **v6 + mano dominante por centroide** | **99,66 %*†** | **100 %†** | **0,0086** | **0,10 M** |

\* Media sobre semillas. † Con las versiones de Cronos (PyTorch 2.4.1); v6 en ese mismo entorno: 99,73 % y 100 %. La v7 se eligió por robustez: ante 19 perturbaciones anatómicas y de detección promedia 99,26 % (v6: 98,80 %) y, con ruido, 99,96 % (v6: 98,40 %).

**Qué funcionó, en orden de impacto:**

| Decisión | Efecto medido |
|---|---|
| Canonicalización de mano dominante | LOSO, fold M02 (zurdo): 22–36 % → >97 % |
| Mano fantasma (aumentación) | LOSO, GRU: 95,8 % → 99,9 % |
| **Quitar las features del rostro** | Validación exigente, GRU: 97,7 % → 99,45 %; permite eliminar el ensamble |
| Ensamble red + ExtraTrees (v2–v5) | Validación exigente: 95,2 % → 98,7 % (hasta encontrar el problema del rostro) |
| Mixup | Validación exigente, GRU: 94,0 % → 95,8 % |
| Aumentación fuerte (×1,5) + deformación temporal | Validación exigente, GRU: 95,8 % → 97,3 % |
| BiGRU de 1 capa en vez de 2 | Más precisa y 39 % menos GFLOPs |
| Mano dominante por el centroide de la mano (v7) | Robustez con ruido: 98,4 % → 99,96 %; global: 98,8 % → 99,3 %; sin costo |

**Qué no funcionó:**
- Espejo aleatorio para todas las clases en lugar de canonicalizar (LOSO 94,8 %).
- Test-time augmentation con recortes temporales: sin efecto medible.
- Regresión logística como miembro adicional: empeora el ensamble.
- Conv1D + Transformer: inestable entre semillas (M02 entre 91,7 % y 97,6 %).
- TCN (convoluciones dilatadas): 90,3 % en la validación exigente.
- GRU más pequeña (64/32, proyección de 64 o 24 pasos temporales): más barata, pero pierde 0,2–0,6 puntos.
- GRU unidireccional o con 30 pasos temporales: algo más barata, pero pierde ~0,2 puntos.
- ExtraTrees junto a la GRU sin rostro: no mejora (99,3 % contra 99,45 %).
- Barrido final con las versiones de Cronos (validación exigente, 3 semillas; v6 = 99,73 %): destilación de 3 redes en una (99,39 %), ángulos de los dedos (99,14 %), redes más angostas (c32: 99,51 %; c48: 99,02 %), más ruido en la aumentación (99,56 %), suavizado temporal (99,68 %), pérdidas de mano más largas (99,35 %).
- Ensamble de 2 semillas de v6: 99,82 % en la validación exigente, pero predicciones idénticas a v6 en el test y el doble de costo.

**Limitaciones (sección 9 del manual):**
- Solo 5 señas y 4 personas. Cada muestra pesa 0,27 % en LOSO, así que diferencias menores a ~1 % no son significativas.
- Las tres vistas de una ejecución están correlacionadas: hay menos ejecuciones independientes que videos.
- La canonicalización es una heurística (v7: acierta en 1.115/1.125 muestras de entrenamiento, y en al menos 1.111 bajo ruido o variaciones anatómicas); sus fallos se concentran en señas bimanuales, que el modelo ya ve espejadas durante el entrenamiento.
- La condición más difícil es perder una mano durante un tramo continuo del 40 % del clip (≈ 90 %). Entrenar con pérdidas más largas la mejora hasta ≈ 93 %, pero baja la validación exigente; se prefirió no sacrificarla.
- **Prescindir del rostro es una decisión válida para estas 5 señas**, cuyos rasgos no manuales aportan poco. En un vocabulario mayor de LSC, la expresión facial es gramaticalmente relevante: habría que modelarla con features normalizadas por persona, no con su geometría absoluta.
- Un buen resultado en el firmante de test mide desempeño en esa persona, no garantiza generalización a toda la población señante.
- Los GFLOPs reportados no incluyen la extracción con MediaPipe, porque la realizó la organización.
- La energía reportada aquí se midió en un Ryzen 7 3700X como referencia; la cifra oficial corresponde a la ejecución en el servidor Cronos.
