> **Documento histórico** (bitácora de trabajo del 4 y 5 de noviembre). Ya no refleja el estado actual: el modelo final es la **versión 7**, validada en el servidor Cronos. El estado vigente está en [README.md](../README.md) y [REPORTE_TECNICO.md](REPORTE_TECNICO.md). Las rutas que menciona son las de esa época; por ejemplo, `experiments/` hoy es `pruebas/experimentos/`.

# Resultados del trabajo nocturno (4–5 nov 2026)

> La **versión 2** sigue intacta en `outputs/submission.csv` y `outputs/models/`. La nueva **versión 3** está **aparte**, en `outputs/v3/`. Tú decides cuál entregar.

## Resumen

| | v1 | v2 (actual) | **v3 (nueva)** |
|---|---|---|---|
| Composición | 6 GRU | 3 GRU + 3 ExtraTrees | 3 GRU con aumentación fuerte + 3 ExtraTrees aumentados con ángulos de dedos |
| **Prueba dura** (entrena con 1 persona, valida con 2) | 95,2 % | 98,7 % | **99,1 %** |
| LOSO (entrena con 2 personas, valida con 1) | 100 % | 99,8 % (2 errores) | 99,9 % (1 error) |
| log-loss, prueba dura (menos = más seguro) | 0,266 | 0,334 | **0,274** |
| Predicciones dudosas, prueba dura | 157 | 207 | **134** |

**Recomendación:** entregar la **v3**. Mejora a la v2 en las dos validaciones y en todas las métricas a la vez: acierto, confianza y casos dudosos. La mejora es moderada (+0,4 puntos en la prueba dura), porque ya estamos cerca del techo medible con 3 personas. Lo más valioso es que el modelo duda en un 35 % menos de casos, lo que debería ayudar con la persona nueva del test.

## Qué probé esta noche (todo medido sin usar el test)

| Idea | Resultado | ¿Se usa en v3? |
|---|---|---|
| **ExtraTrees con copias aumentadas** (geometría, espejo bimanual, mano fantasma) | Solo: 93,6 % → 95,6 %; LOSO 98,4 % → 98,8 % | ✅ (4 copias) |
| **Ángulos de los dedos + orientación de la palma** (22 features nuevas por mano) | Pequeña mejora en ExtraTrees; GRU sola 96,5 % → 97,5 % | ✅ en ExtraTrees |
| **Aumentación más fuerte en la GRU** (×1,5) | GRU sola 96,5 % → 97,3 %; ensamble 98,9 % → 99,1 % | ✅ |
| Aumentación aún más fuerte (×2,0) | GRU sola 98,1 %, pero ensamble igual (99,0 %); sin verificar en LOSO | ❌ sin ganancia clara |
| GRU con 60 épocas | GRU sola 97,8 %, pero ensamble 98,9 % (no mejora) | ❌ |
| Red convolucional temporal (TCN) | 90,3 % sola; empeora el ensamble | ❌ |
| Cambiar los pesos red/árboles | 50/50 ya es lo óptimo | — |

**Conclusión técnica:** todas las buenas combinaciones convergen en ~99,0–99,1 % en la prueba dura. Seguir probando variantes ya no da mejoras medibles (0,1 punto ≈ 2 muestras) y aumenta el riesgo de elegir algo "por suerte". Por eso cerré la búsqueda aquí.

## Archivos nuevos
- `outputs/v3/submission.csv`: predicciones de la v3 (validadas contra la plantilla).
- `outputs/v3/models/`: modelos de la v3.
- `train_v3.py`: entrena la v3 desde cero.
- `experiments/hard/`, `experiments/run_hard_tab.py` y los logs: evidencia de todos los experimentos.

## Si decides usar la v3
Pídeme **"promueve la v3"** y yo:
1. Copio la v3 a `outputs/submission.csv` y `outputs/models/`, dejando la v2 respaldada en `outputs/v2/`.
2. Actualizo el notebook, lo ejecuto de punta a punta y verifico.
3. Actualizo el reporte técnico.
4. Te paso los comandos para subir la "Tercera version" a GitHub.

---

## Actualización (5 nov, mediodía): versión 4 = versión OFICIAL

Las bases desempatan (diferencia ≤ 0,5 puntos) por **menos GFLOPs por muestra** y luego por **menos parámetros**, y exigen reportar la **energía medida con CodeCarbon**. Por eso se buscó la configuración más eficiente sin perder desempeño:

| | v3 | **v4 (oficial)** |
|---|---|---|
| Composición | 3 GRU + 3 ExtraTrees | **1 GRU + 1 ExtraTrees compacto** |
| Validación exigente | 99,1 % | **99,2 %** |
| LOSO | 99,9 % | **99,9 %** |
| GFLOPs por muestra | 0,048 | **0,016** (3 veces menos) |
| Parámetros | 2,83 M | **0,33 M** (9 veces menos) |
| Latencia por muestra | 610 ms | **68 ms** |
| Energía de entrenamiento (tu PC) | — | 0,0035 kWh · 0,9 g CO₂ · 157 s |

- `outputs/submission.csv` y `outputs/models/` ahora contienen la **v4**. La v2 y la v3 quedan respaldadas en `outputs/v2/` y `outputs/v3/`.
- **Pendiente:** ejecutar el notebook con `RETRAIN=True` en el **clúster UNAB** para la medición oficial de energía y completar la sección 7 del reporte.

---

## Actualización (5 nov, tarde): versión 5 = versión OFICIAL

Más búsqueda de eficiencia: una **BiGRU de 1 capa** (en vez de 2) resultó **más precisa y más barata**.

| | v4 | **v5 (oficial)** |
|---|---|---|
| Validación exigente (media sobre semillas) | 99,00 % | **99,16 %** |
| LOSO | 99,91 % | **99,91 %** |
| GFLOPs por muestra | 0,016 | **0,010** |
| Parámetros | 0,33 M | **0,25 M** |
| Energía de entrenamiento (tu PC) | 0,0035 kWh · 157 s | **0,0024 kWh · 109 s** |

Descartadas, por perder precisión: GRU unidireccional, 30 pasos temporales y ExtraTrees de 100 árboles. La v4 queda respaldada en `outputs/v4/`.

---

## Actualización (5 nov, tarde): versión 6 = versión OFICIAL

**Hallazgo: el rostro identifica a la persona, no a la seña.** La misma red **sin** features faciales mejora en las 3 semillas en la validación exigente (de 97,7 % a 99,45 % de media). Con eso, **una sola red** supera a todos los ensambles anteriores:

| | v5 | **v6 (oficial)** |
|---|---|---|
| Composición | GRU + ExtraTrees | **1 GRU sin rostro (100 % deep learning)** |
| Validación exigente | 99,16 % | **99,45 %** (99,82 % con la semilla usada) |
| LOSO | 99,91 % | **99,91 %** |
| GFLOPs | 0,010 | **0,0086** |
| Parámetros | 255 mil | **99 mil** |
| Latencia | 59 ms | **12 ms** |

**Diferenciadores nuevos:**
- Análisis lingüístico de los parámetros de la LSC: la configuración domina; Hola depende de la ubicación.
- Pruebas de robustez: 99,5 % con la mitad de las manos perdidas y 99,6 % con la cámara inclinada 20°.
- 6 figuras profesionales y el reporte en PDF (`REPORTE_TECNICO.pdf`).
