## 11. Conclusiones y limitaciones

**Evolución del modelo (todo medido sin usar el test):**

| Versión | Composición | Validación exigente | LOSO | GFLOPs/muestra | Parámetros |
|---|---|---|---|---|---|
| v1 | 6 BiGRU | 95,2 % | 100 % | 0,093 | 1,13 M |
| v2 | 3 BiGRU + 3 ExtraTrees | 98,7 % | 99,8 % | 0,048 | 1,20 M |
| v3 | 3 BiGRU fuertes + 3 ExtraTrees aumentados | 99,1 % | 99,9 % | 0,048 | 2,83 M |
| v4 | 1 BiGRU (2 capas) + 1 ExtraTrees compacto | 99,0 % | 99,9 % | 0,016 | 0,33 M |
| **v5 (final)** | **1 BiGRU (1 capa) + 1 ExtraTrees compacto** | **99,2 %** | **99,9 %** | **0,010** | **0,25 M** |

*Validación exigente de v4 y v5: media sobre las 9 combinaciones de semillas (red × árboles).*

**Qué funcionó, en orden de impacto:**

| Decisión | Efecto medido |
|---|---|
| Canonicalización de mano dominante | LOSO, fold M02 (zurdo): 22–36 % → >97 % |
| Mano fantasma (aumentación) | LOSO, GRU: 95,8 % → 99,9 % |
| Ensamble red + ExtraTrees | Validación exigente: 95,2 % (v1) → 98,7 % (v2) |
| Mixup | Validación exigente, GRU: 94,0 % → 95,8 % |
| Aumentación fuerte (×1,5) + deformación temporal | Validación exigente, GRU: 95,8 % → 97,3 % |
| ExtraTrees con copias aumentadas | Validación exigente, ExtraTrees: 93,6 % → 95,6 % |
| Ensamble mínimo (1 + 1) | Desempeño equivalente a 3 + 3 con 3 veces menos GFLOPs |
| BiGRU de 1 capa en vez de 2 | Validación exigente 99,00 % → 99,16 % con 39 % menos GFLOPs |

**Qué no funcionó:**
- Espejo aleatorio para todas las clases en lugar de canonicalizar (LOSO 94,8 %).
- Eliminar las features absolutas de pose y rostro (LOSO 94,8 %).
- Deformación temporal sin mixup (validación exigente 93,3 %).
- Test-time augmentation con recortes temporales: sin efecto medible.
- Regresión logística como miembro adicional: empeora el ensamble.
- Conv1D + Transformer: inestable entre semillas (M02 entre 91,7 % y 97,6 %).
- TCN (convoluciones dilatadas): 90,3 % en la validación exigente; empeora el ensamble.
- GRU más pequeña (64/32) o con 24 pasos temporales: más barata, pero pierde 0,2–0,4 puntos y es más variable entre semillas.
- GRU unidireccional o con 30 pasos temporales: algo más barata que la de 1 capa (9,7 y 7,9 MFLOPs), pero pierde ~0,2 puntos.
- ExtraTrees de 100 árboles: menos parámetros, pero pierde ~0,1 punto.
- Aumentación ×2,0 o 60 épocas: mejoran la red sola, pero no el ensamble.

**Limitaciones (sección 9 del manual):**
- Solo 5 señas y 4 personas. Cada muestra pesa 0,27 % en LOSO, así que diferencias menores a ~1 % no son significativas.
- Las tres vistas de una ejecución están correlacionadas: hay menos ejecuciones independientes que videos.
- La canonicalización es una heurística (acierta en 1.114/1.125 muestras de entrenamiento); sus fallos se concentran en señas bimanuales, que el modelo ya ve espejadas durante el entrenamiento.
- Un buen resultado en el firmante de test mide desempeño en esa persona, no garantiza generalización a toda la población señante.
- Se usaron únicamente los landmarks entregados; los GFLOPs reportados no incluyen la extracción con MediaPipe, porque la realizó la organización.
- La energía reportada aquí se midió en un Ryzen 7 3700X como referencia; la cifra oficial corresponde a la ejecución en el clúster UNAB.
