#!/bin/bash --login
# Чистый MPI: процесс на каждое ядро (14 на узел), у каждого процесса один поток.
# sbatch --nodes=8 slurm/pure_mpi.sh
#SBATCH --partition=test
#SBATCH --time=0-00:15:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=14
#SBATCH --cpus-per-task=1

module load slurm
module load anaconda3/3.7.0 mpich/3.4.2-gcc
source activate mypyenv

# Без этой строки каждый из 14 процессов узла запустит ещё по 14 потоков BLAS.
export OMP_NUM_THREADS=1
srun --mpi=pmi2 --cpu-bind=cores python src/cg_hybrid.py --M 90000 --N 70000 --maxiter 400
