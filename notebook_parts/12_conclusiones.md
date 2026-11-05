## 11. Conclusiones y limitaciones

**Qué funcionó, en orden de impacto (medido con LOSO):**

| Decisión | Efecto |
|---|---|
| Canonicalización de mano dominante | Fold M02 (zurdo): 22–36 % → >97 % |
| Mano fantasma (aumentación) | GRU: 95,8 % → 99,9 % (corrige *Con gusto* con la mano no dominante visible) |
| Modelo más pequeño + dropout 0,4 | GRU: 94,6 % → 95,8 % |
| Espejo de señas bimanuales | Robustez cuando la lateralidad de *Aromática*/*Qué necesitas* es ambigua |
| Ensamble de 2 configuraciones × 3 semillas | 0 errores LOSO y menos casos de baja confianza que cada modelo solo |

**Qué no funcionó:**
- Espejo aleatorio para todas las clases en lugar de canonicalizar (94,8 %).
- Eliminar las features absolutas de pose y rostro (94,8 %).
- Modelos tabulares como modelo final: ExtraTrees llega a 98,0 %, pero queda por debajo de las redes con mano fantasma.
- Conv1D + Transformer con mano fantasma: 99,2 % con una semilla, pero 98,5 % de media con 3 semillas y 91,7 % en M02 con algunas semillas. Es inestable, así que se descartó del ensamble porque le añadía errores.

**Limitaciones (sección 9 del manual):**
- Solo 5 señas y 4 personas. Validar con 3 folds de 375 muestras implica que cada muestra pesa 0,27 %, así que diferencias menores a ~1 % entre configuraciones no son significativas.
- Las tres vistas de una ejecución están correlacionadas: hay menos ejecuciones independientes que videos.
- La canonicalización es una heurística (acierta en ~99 % de las muestras de entrenamiento); sus fallos se concentran en señas bimanuales, que el modelo ya ve espejadas durante el entrenamiento.
- Un buen resultado en el firmante de test mide desempeño en esa persona, no garantiza generalización a toda la población señante.
- Se usaron únicamente los landmarks entregados. Los videos solo se consultaron para confirmar resolución, fps y número de fotogramas; no se usaron como entrada del modelo.
