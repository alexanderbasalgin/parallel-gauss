#!/bin/bash
# Замеры C+MPI и Python+MPI: 1..112 процессов.
# Укажите число узлов так, чтобы на них было не меньше 112 ядер
# (например, -N 4 для узлов по 28 ядер или -N 3 для узлов по 48 ядер):
#   sbatch -N 4 bench/mpi.sbatch                      (из корня проекта)
#   N_LIST="8000" PROCS="1 28 56 112" sbatch -N 4 bench/mpi.sbatch
#SBATCH --job-name=gauss-mpi
#SBATCH --ntasks=112
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=results/mpi-%j.log
##SBATCH --partition=<раздел>
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source bench/env.sh
source bench/common.sh

N_LIST=${N_LIST:-"2000 4000 8000"}
PROCS=${PROCS:-"1 2 4 8 16 28 32 48 56 64 84 96 112"}
REPS=${REPS:-3}
IMPLS=${IMPLS:-"mpi py"}
TAG=${SLURM_JOB_ID:-local}
CSV=results/mpi-$TAG.csv
LOG=results/mpi-$TAG.out

make -s || exit 1
print_env >"$LOG"
csv_header >"$CSV"

for n in $N_LIST; do
    for p in $PROCS; do
        for rep in $(seq "$REPS"); do
            for impl in $IMPLS; do
                case $impl in
                mpi) run_case "$CSV" "$rep" $MPIRUN "$p" bin/gauss_mpi --gen "$n" ;;
                py) run_case "$CSV" "$rep" $MPIRUN "$p" "$PYTHON" python/gauss_mpi.py --gen "$n" ;;
                esac
            done
        done
    done
done
echo "Готово: $CSV"
