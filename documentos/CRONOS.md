# Entrenar y validar en el servidor Cronos

Paso a paso para correr la solución LSC5 (modelo v7) en Cronos, del 19 al 25 de noviembre. Todo funciona solo con CPU: la GPU del servidor está bloqueada para todos los grupos.

**Qué se obtiene:**

| Trabajo | Duración estimada | Resultado |
|---|---|---|
| `job_final` | ~5 min | `outputs/cronos/submission.csv`, energía con CodeCarbon, GFLOPs y latencia **medidos en Cronos** |
| `job_validar` | ~20 min | Métricas por sesión (protocolo del manual) y LOSO, con reporte por clase y matriz de confusión |
| `job_notebook` (opcional) | ~10 min | `LSC5_solucion_cronos.ipynb`: el notebook de entrega ejecutado en Cronos, con el reentrenamiento y la energía |
| `job_barrido` (recomendado) | ~15–40 min por tamaño | `pruebas/experimentos/barrido/tabla.md`: compara variantes del modelo y ensambles de semillas (ya hecho; opcional) |

Los datos de acceso (IP, puerto, usuario y contraseña) los envía la organización a cada grupo por correo; no se publican aquí. En los comandos, reemplaza `<puerto>`, `<usuario>` e `<ip>` por los tuyos.

## 1. En tu PC: empaquetar y subir

En PowerShell, desde la carpeta del repositorio:

```powershell
powershell -ExecutionPolicy Bypass -File cronos\empaquetar.ps1
scp -P <puerto> lsc5_cronos.zip <usuario>@<ip>:~/
```

## 2. En el servidor: preparar (una sola vez)

```bash
ssh -p <puerto> <usuario>@<ip>
passwd                                  # recomendado en el primer ingreso; avisa a tu grupo
unzip -q -o lsc5_cronos.zip             # crea ~/lsc5
bash ~/lsc5/cronos/preparar.sh
```

`preparar.sh` hace lo siguiente:
1. Descomprime solo los landmarks de train y test, no los videos (~1 GB en vez de ~9 GB).
2. Instala `codecarbon` sin cambiar las versiones de numpy ni torch del servidor.
3. Comprueba que el proyecto encuentra 1.125 clips de train.

Si el servidor no tiene internet y `codecarbon` no se instala, todo funciona igual. La energía se estima con el tiempo de CPU y el TDP del procesador, y queda marcada como estimación.

## 3. Lanzar los trabajos

Cada grupo puede correr 2 trabajos a la vez, así que estos dos corren en paralelo:

```bash
cd ~/lsc5
sbatch cronos/job_final.sbatch
sbatch cronos/job_validar.sbatch
squeue -u $USER                         # R = corriendo, PD = en cola
tail -f logs/lsc5_final_*.out           # Ctrl+C para dejar de mirar (el trabajo sigue)
```

Cuando termine uno, lanza el notebook si lo vas a entregar:

```bash
sbatch cronos/job_notebook.sbatch
```

## 3b. Barrido final (opcional, ya hecho)

**Ya se hizo (20 nov), con el dataset real y las mismas versiones de Cronos:** el modelo final es v7 (v6 con la mano dominante por centroide). Los resultados están en `pruebas/experimentos/barrido/tabla.md`, `pruebas/experimentos/robustez/resultados.json` y en el reporte, §8 y §9. Este paso es **opcional** y solo sirve para repetirlo en el servidor:

```bash
sbatch cronos/job_barrido.sbatch c32
sbatch cronos/job_barrido.sbatch c48
# cuando terminen los dos:
python pruebas/experimentos/barrido_cronos.py          # tabla final y variante recomendada (segundos)
cat pruebas/experimentos/barrido/tabla.md
```

El script imprime la variante recomendada (por ejemplo `v6_ens2` o `c32_ens2`) y los dos comandos para confirmarla y entrenarla:

```bash
sbatch cronos/job_validar.sbatch --variante <recomendada> --esquemas loso sesion
sbatch cronos/job_final.sbatch --variante <recomendada>
```

Los resultados quedan en `outputs/cronos/validacion_<recomendada>/` y `outputs/cronos_<recomendada>/`, sin pisar los del modelo final.

## 4. Revisar resultados

```bash
cat outputs/cronos/run_info.json                       # energía, GFLOPs, latencia, hardware, concordancia
head -5 outputs/cronos/submission.csv
cat outputs/cronos/validacion/resumen.json             # accuracy y F1 de cada esquema
cat outputs/cronos/validacion/sesion/reporte_clasificacion.txt
sacct -X -S 2026-11-19 -o JobID,JobName%15,AllocCPUS,Elapsed,TotalCPU,MaxRSS,State   # recursos (manual 7.7)
```

`run_info.json → concordancia` compara la submission de Cronos con la entregada (`entregables/submission.csv`). Lo esperable es una concordancia muy alta, porque es el mismo modelo reentrenado en otra CPU y con otra versión de PyTorch.

## 5. Bajar los resultados a tu PC

En PowerShell, desde la carpeta del repositorio:

```powershell
scp -P <puerto> -r "<usuario>@<ip>:lsc5/outputs/cronos/*" pruebas/resultados_cronos/
scp -P <puerto> -r "<usuario>@<ip>:lsc5/outputs/cronos_*" pruebas/      # si entrenaste otra variante
scp -P <puerto> -r "<usuario>@<ip>:lsc5/pruebas/experimentos/barrido/*" pruebas/experimentos/barrido/
scp -P <puerto> "<usuario>@<ip>:lsc5/pruebas/experimentos/hard/noface_*" pruebas/experimentos/hard/
scp -P <puerto> <usuario>@<ip>:lsc5/LSC5_solucion_cronos.ipynb entregables/
scp -P <puerto> -r <usuario>@<ip>:lsc5/logs .
```

La energía oficial ya está en el informe (§11). Si repites la medición, actualiza `documentos/REPORTE_TECNICO.md` y regenera el PDF con `python make_pdf.py`.

## 6. Entregar en latamiachallenge.com

- **Predicciones:** `entregables/submission.csv` (idéntica a la generada en Cronos), con las columnas `video_id,predicted_sign` y las etiquetas `sign_01`…`sign_05`. Confirma con el docente si piden el nombre o el número de la clase.
- **Notebook:** `entregables/LSC5_solucion_cronos.ipynb`, ejecutado en Cronos.
- **Informe:** `entregables/REPORTE_TECNICO.pdf`.

## Si algo falla

| Síntoma | Solución |
|---|---|
| El trabajo termina al instante y no hay `.out` | Falta la carpeta `logs/`: `mkdir -p ~/lsc5/logs` y vuelve a enviar |
| `Dataset no encontrado` | `ls ~/Dataset/train/landmarks` debe mostrar `sign_01…05`; si no, vuelve a correr `preparar.sh` |
| `ModuleNotFoundError: lsc5` | Envía los trabajos desde `~/lsc5` (`cd ~/lsc5` antes de `sbatch`) |
| `$'\r': command not found` | Fines de línea de Windows: `sed -i 's/\r$//' ~/lsc5/cronos/*.sh ~/lsc5/cronos/*.sbatch` |
| Avisos de CUDA | Son normales: no hay GPU para estudiantes |
