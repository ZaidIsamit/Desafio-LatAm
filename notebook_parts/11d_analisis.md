## 10.2 ¿Qué aprendió el modelo? Parámetros de la Lengua de Señas

Las lenguas de señas se describen con parámetros: **configuración** (forma de la mano), **orientación**, **ubicación** (dónde se hace), **movimiento** y **rasgos no manuales** (expresión facial). Para saber qué parámetro usa el modelo en cada seña:
1. Se entrena el modelo final dejando fuera a cada firmante (LOSO).
2. Sobre el firmante no visto, se **desordenan entre videos** las features de un parámetro.
3. Se mide cuánto cae el acierto.

Una caída grande significa que el modelo depende de ese parámetro para esa seña.

Lectura lingüística del modelo final (v6):
- La **configuración** de la mano es el parámetro principal (45 puntos de caída en promedio).
- **Hola** depende sobre todo de la **ubicación** (56 puntos): la mano junto a la frente.
- El **movimiento** pesa sobre todo en **Aromática**.
- La orientación de la palma no aparece como parámetro separado, porque ya está codificada en la forma 3D de la mano.
- El modelo final **no usa el rostro** (ver hallazgo de la sección 9.1). En el modelo anterior, que sí lo usaba, el rostro aportaba solo 1 punto.
