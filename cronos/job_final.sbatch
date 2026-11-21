#!/bin/bash
#SBATCH --job-name=lsc5_final
#SBATCH --partition=estudiantes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Entrena el modelo final v7, mide energía (CodeCarbon, solo este proceso), GFLOPs y latencia,
# y genera outputs/cronos/submission.csv.   Enviar desde ~/lsc5:  sbatch cronos/job_final.sbatch
source ~/venv_entrenamiento/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd ~/lsc5
echo "Nodo $(hostname) · job $SLURM_JOB_ID · $SLURM_CPUS_PER_TASK CPU · $(date)"
python -u train_final.py "$@"
echo "Fin $(date)"
