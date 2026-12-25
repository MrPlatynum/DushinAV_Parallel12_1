#!/bin/bash --login
# Промежуточный вариант: 2 процесса на узел по 7 потоков (по процессу на сокет/половину ядер).
# sbatch --nodes=8 slurm/mixed.sh
#SBATCH --partition=test
#SBATCH --time=0-00:15:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=7

module load slurm
module load anaconda3/3.7.0 mpich/3.4.2-gcc
source activate mypyenv

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun --mpi=pmi2 --cpu-bind=cores python src/cg_hybrid.py --M 90000 --N 70000 --maxiter 400
