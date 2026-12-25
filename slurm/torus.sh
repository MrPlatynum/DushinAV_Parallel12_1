#!/bin/bash --login
# Пример 12-2 (тор, отложенные запросы) в гибридном режиме: узлов — полный квадрат, по процессу на узел.
# sbatch --nodes=16 slurm/torus.sh
#SBATCH --partition=compute
#SBATCH --time=0-00:30:00
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=14

module load slurm
module load anaconda3/3.7.0 mpich/3.4.2-gcc
source activate mypyenv

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun --mpi=pmi2 --cpu-bind=cores python scripts/worker.py torus 90000x70000
