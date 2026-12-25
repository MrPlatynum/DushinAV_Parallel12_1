#!/bin/bash
# Серия для графиков T(узлы), S, E: каждая конфигурация на 1, 2, 4, 8, 15 узлах (15 — предел раздела test).
mkdir -p logs
for nodes in 1 2 4 8 15; do
    for job in hybrid pure_mpi mixed; do
        sbatch --nodes=$nodes --job-name=${job}_$nodes --output=logs/${job}_${nodes}.out slurm/$job.sh
    done
done
