#!/bin/bash
#SBATCH --job-name=lsc5_validar
#SBATCH --partition=estudiantes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Validación sin fuga de datos (por sesión, como el manual, y LOSO) con métricas, reporte por
# clase y matriz de confusión en outputs/cronos/validacion/.
# Enviar desde ~/lsc5:  sbatch cronos/job_validar.sbatch   (opcional: --semillas 0 1 2)
source ~/venv_entrenamiento/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd ~/lsc5
echo "Nodo $(hostname) · job $SLURM_JOB_ID · $SLURM_CPUS_PER_TASK CPU · $(date)"
python -u validate_cronos.py "$@"
echo "Fin $(date)"
