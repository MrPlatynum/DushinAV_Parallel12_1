#!/bin/bash --login
# Гибрид: один процесс MPI на узел, внутри узла 14 потоков OpenBLAS (лекция 13).
# Число узлов задаётся при отправке: sbatch --nodes=8 slurm/hybrid.sh
#SBATCH --partition=test
#SBATCH --time=0-00:15:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=14

module load slurm
module load anaconda3/3.7.0 mpich/3.4.2-gcc
source activate mypyenv

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun --mpi=pmi2 --cpu-bind=cores python src/cg_hybrid.py --M 90000 --N 70000 --maxiter 400
