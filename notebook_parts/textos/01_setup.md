## 1. Configuración del entorno

La primera celda de código prepara el entorno de ejecución. En primer lugar, localiza el conjunto de datos sin depender de una ruta fija, buscando la estructura esperada, es decir, las carpetas de entrenamiento sign_01 a sign_05 y el archivo submission_template.csv del conjunto de evaluación. Busca en la variable de entorno LSC5_DATA, en la carpeta Dataset del proyecto y en la carpeta Dataset del directorio personal, que es la ubicación utilizada en el servidor Cronos. De esta forma, el mismo cuaderno funciona sin modificaciones tanto en un computador personal como en el servidor.

En segundo lugar, define dos banderas que controlan el costo de la ejecución. La bandera RETRAIN indica si el modelo final se reentrena desde cero midiendo su energía, o si se utilizan los pesos ya guardados. La bandera RUN_LOSO indica si se recalcula la validación que deja fuera a un participante, o si se utilizan sus resultados guardados. Ambas se pueden activar mediante variables de entorno, lo que permite controlarlas desde un trabajo del gestor de colas sin editar el cuaderno.

Por último, fija el número de hilos de cálculo de PyTorch. En el servidor Cronos se utilizan exactamente los procesadores asignados por el gestor de colas Slurm, con el fin de no interferir con los trabajos de otros grupos; en otros equipos se utilizan como máximo ocho hilos.
