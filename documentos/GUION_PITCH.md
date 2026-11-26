# Guion del pitch LSC5

Zaid Ignacio Isamit Alvial e Iván Mandiola González, Universidad Andrés Bello. Duración objetivo: 7 minutos de presentación y 3 de preguntas.

## Guion

### Lámina 1. Portada

**Zaid** · 0:00–0:20

Buenos días. Somos Zaid Isamit e Iván Mandiola, de la Universidad Andrés Bello. Lo que ven son los puntos corporales de una persona haciendo la seña «Hola», con todos sus fotogramas superpuestos, como una fotografía de larga exposición. Nuestra pregunta fue: ¿puede un modelo reconocer las señas de alguien que nunca vio?

### Lámina 2. Para quién

**Zaid** · 0:20–0:45

Las cinco señas del desafío forman una conversación de cafetería: hola, qué necesitas, café, aromática y con gusto. Para la comunidad sorda que se comunica en LSC, un reconocedor solo sirve si funciona con personas que no participaron en el entrenamiento. Por eso planteamos el objetivo como generalización a un firmante nuevo.

### Lámina 3. El problema

**Zaid** · 0:45–1:05

Los datos son puntos de MediaPipe Holistic, 1.662 valores por fotograma. Entrenamos con tres personas, de 375 videos cada una, y se evalúa con una cuarta. Aquí están las tres a la misma escala: cambian el cuerpo, la distancia a la cámara y el ritmo. Además, M02 firma con la mano izquierda.

### Lámina 4. El método

**Zaid** · 1:05–1:40

Con un clip real: primero, los valores crudos. Segundo, un marco corporal: centramos en el punto medio de los hombros, escalamos por su ancho y reflejamos el clip para que la mano dominante quede a la derecha. Tercero, 370 variables por fotograma: posición y forma de cada mano, distancias y velocidades, sin rostro. Cuarto, una GRU bidireccional de una capa lee 40 fotogramas, y una capa de atención pondera los más informativos; estas barras son sus pesos reales. Quinto, una capa lineal entrega la probabilidad de cada seña.

### Lámina 5. Pista 1: lateralidad

**Zaid** · 1:40–2:05

Sin normalizar la lateralidad, validar con la persona zurda daba entre 22 y 36 por ciento: el modelo veía sus señas en espejo. La canonicalización decide la mano dominante con un puntaje de la propia mano, que combina fracción de detección, recorrido y altura, y refleja el clip cuando es la izquierda. Con eso, esta persona llega a 100 por ciento.

### Lámina 6. Demostración

**Zaid** · 2:05–2:30

Una demostración real. Entrenamos el modelo sin la persona zurda y le pasamos su clip de «Hola». Las barras son la probabilidad con los fotogramas vistos hasta ese momento: desde el fotograma 15 de 59 la predicción no cambia, y termina en 92 por ciento. Ese mismo modelo acierta los 375 videos de esta persona. Iván continúa.

### Lámina 7. Pistas 2 a 4: atajos

**Iván** · 2:30–3:10

Encontramos tres atajos que no generalizan. Uno, reconocía las señas bimanuales por la sola presencia de la segunda mano; lo corregimos insertando una mano fantasma inmóvil, y la validación dejando fuera a una persona subió de 95,8 a 99,9. Dos, el rostro es el 84 por ciento del vector y codifica identidad; quitarlo subió la validación exigente de 97,7 a 99,45. Tres, el temblor inflaba el recorrido de la muñeca e invertía la mano dominante; medirlo sobre el centroide de los 21 puntos lo corrigió: con ruido, de 98,4 a 99,96.

### Lámina 8. Resultados

**Iván** · 3:10–3:35

Medimos en Cronos, con Slurm y cuatro núcleos; abajo está la salida real. Con el protocolo por sesión del manual, 100 por ciento de exactitud y F1 macro 1,0 en 250 videos, frente a un baseline de 82. Dejando fuera a cada persona, 0 errores en 1.125 videos. Y entrenando con una sola persona, 99,66 de media en tres semillas.

### Lámina 9. Experimentos frente al baseline

**Iván** · 3:35–4:15

Arriba, las referencias del manual por sesión; abajo, nuestros experimentos con la validación exigente, media y desviación de tres semillas. La exactitud es la fracción de videos correctos; el F1 macro promedia el F1 de cada seña, así que baja si una seña falla aunque el total sea alto. Validamos por sesión porque los clips de una sesión son casi idénticos: al azar, quedarían gemelos a ambos lados. Se ve la progresión desde 87,8 de la regresión logística hasta 99,45 al quitar el rostro. La 6 y la 7 empatan aquí; elegimos la 7 por robustez.

### Lámina 10. Errores y sobreajuste

**Iván** · 4:15–4:50

En la validación exigente hay 23 errores en 6.750 predicciones, casi todos en Qué necesitas, la seña que más depende de la forma de la mano: si los dedos se detectan mal, cae en Con gusto o en Aromática. Para el sobreajuste miramos las curvas con personas no vistas: la exactitud se estabiliza y la pérdida de validación se aplana sin volver a subir. Lo controlamos con dropout, decaimiento de pesos, suavizado de etiquetas, mixup y aumentaciones.

### Lámina 11. Robustez

**Iván** · 4:50–5:15

Para simular otra persona, aplicamos 19 perturbaciones a los puntos crudos: proporciones del cuerpo, rotación de cámara, velocidad, temblor, dedos mal ubicados y pérdida de la mano. En gris el original, en color el perturbado. La versión final promedia 99,26 por ciento, frente a 98,80 de la anterior; el peor caso es perder la mano en el 40 por ciento del clip. Zaid sigue con el costo.

### Lámina 12. Costo

**Zaid** · 5:15–5:40

Las bases desempatan por costo, así que fue un objetivo de diseño. El modelo usa 0,0086 GFLOPs por video, unos 8,6 millones de operaciones incluyendo el preprocesamiento: once veces menos que la primera versión. Tiene 99.430 parámetros y responde en 12 milisegundos en un núcleo. El entrenamiento final en Cronos tomó 88 segundos y 0,00318 kilovatios hora, medidos con CodeCarbon.

### Lámina 13. Rigor

**Zaid** · 5:40–6:00

Quince pruebas automáticas comprueban, entre otras cosas, que un zurdo y un diestro producen la misma entrada y que el entrenamiento es determinista: en Cronos, reentrenar reproduce los pesos bit a bit. El conjunto de prueba se usó solo para la inferencia final, y cada versión se adoptó con una regla fijada antes de ver los resultados.

### Lámina 14. Entrega y limitaciones

**Iván** · 6:00–6:35

Entregamos 375 predicciones, generadas con este modelo; salen 75 por seña, y las revisamos solo después de cerrar la entrega. Las limitaciones: con tres personas de validación, cada error vale 0,27 puntos; quitar el rostro sirve para estas cinco señas, no para la gramática de la LSC; y un 100 por ciento en validación no garantiza el resultado con la persona de prueba. Con una semana más, sumaríamos personas y señas, y probaríamos en vivo con cámara.

### Lámina 15. Cierre

**Zaid e Iván** · 6:35–6:50

(Zaid) En resumen: el modelo generaliza a una persona nueva, resiste otras proporciones y condiciones de captura, y cuesta 0,0086 GFLOPs. (Iván) Cerramos con la última seña de la conversación: con gusto. Muchas gracias; quedamos atentos a sus preguntas.

## Preguntas probables

### ¿Por qué validaron por sesión y no al azar?

**Responde Iván.** Porque los clips de una misma sesión son casi idénticos: misma persona, misma ropa, misma luz y ejecuciones seguidas. Con una división al azar, clips prácticamente gemelos quedan en entrenamiento y en validación, y la exactitud se infla. Además usamos dos validaciones más duras: dejar fuera a una persona completa y entrenar con una sola persona.

### ¿Qué señas confunde más el modelo y por qué?

**Responde Iván.** Qué necesitas con Con gusto, y en menor medida con Aromática. Con importancia por permutación medimos que Qué necesitas es la seña que más depende de la configuración de la mano, con una caída de 53,6 puntos si se desordenan esas variables. Cuando MediaPipe ubica mal los dedos, pierde su rasgo principal. Con Aromática comparte además el ser bimanual.

### ¿Qué cambio mejoró más sus resultados?

**Responde Zaid.** La normalización de la mano dominante. Sin ella, validar con la persona zurda daba entre 22 y 36 por ciento; con ella, más de 97, y hoy 100. Después, quitar el rostro, que subió la validación exigente de 97,7 a 99,45.

### ¿Cómo saben si el modelo está sobreajustado?

**Responde Iván.** Lo medimos donde importa, con personas que el modelo no vio. Las curvas por época muestran que la exactitud de validación se estabiliza y que la pérdida de validación se aplana sin subir. Hay una brecha con entrenamiento, pero es estable. Y la validación exigente, que entrena con una sola persona, sigue en 99,66.

### ¿Qué harían con una semana más?

**Responde Zaid.** Tres cosas: validar con más personas, porque con tres cada error vale 0,27 puntos; ampliar el vocabulario; y probar el sistema en vivo desde una cámara, midiendo la latencia de punta a punta, incluido MediaPipe.

### ¿Un 100 % no es sospechoso?

**Responde Zaid.** Lo revisamos. Son cinco señas bien diferenciadas, sobre puntos ya extraídos, y el test no se usó para nada salvo la predicción final. En la validación más dura sí hay errores, 23 en 6.750, y en las pruebas de estrés bajamos hasta 90 por ciento cuando se pierde la mano. Por eso no prometemos un 100 en la persona de prueba.

### ¿Por qué una GRU y no un Transformer?

**Responde Zaid.** Probamos una combinación de convolución y Transformer y era inestable entre semillas con tan pocos datos; la red convolucional temporal llegó a 90,4. La GRU bidireccional fue la más precisa y estable, y es barata: 99.430 parámetros.

### ¿Por qué quitar el rostro, si la LSC usa expresiones faciales?

**Responde Iván.** Para estas cinco señas la información está en las manos. Con solo tres personas, la geometría facial le servía al modelo para reconocer a la persona, no a la seña. Al quitarlo, la validación exigente mejoró en las tres semillas. Para un vocabulario mayor habría que recuperar el rostro, solo en los rasgos gramaticales.

### ¿Qué pasa si la persona de prueba es zurda?

**Responde Zaid.** Está cubierto: la canonicalización decide la mano dominante en cada video y lo refleja si hace falta. Las pruebas automáticas verifican que un zurdo y un diestro haciendo la misma seña producen exactamente la misma entrada.

### ¿Qué son los GFLOPs y por qué importan?

**Responde Zaid.** Miles de millones de operaciones de punto flotante por muestra. El nuestro usa 0,0086, unos 8,6 millones por video, incluido el preprocesamiento. Importa porque las bases desempatan primero por GFLOPs y luego por parámetros.

### ¿Por qué eligieron la versión 7 si la 6 tiene 99,73 en la validación exigente?

**Responde Iván.** La diferencia, 0,07 puntos, es menor que la variación entre semillas: menos de dos muestras de 2.250. En cambio, la 7 es más robusta: 99,26 frente a 98,80 en las 19 pruebas de estrés, y con ruido en los puntos sube de 98,4 a 99,96. La regla de adopción estaba fijada antes de los resultados.

### ¿El modelo sabe cuándo duda?

**Responde Iván.** Sí. En la validación exigente, de 6.308 predicciones con confianza de 0,6 o más, solo una fue incorrecta; los demás errores ocurrieron con confianza menor.
