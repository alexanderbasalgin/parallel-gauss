#!/bin/bash
# Замеры pthreads и OpenMP на одном узле: 1..48 потоков.
#   sbatch bench/threads.sbatch                       (из корня проекта)
#   N_LIST="4000" THREADS="1 8 48" REPS=1 sbatch bench/threads.sbatch
#SBATCH --job-name=gauss-threads
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=results/threads-%j.log
#SBATCH --partition=cascade
#SBATCH --hint=nomultithread
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source bench/env.sh
source bench/common.sh

N_LIST=${N_LIST:-"2000 4000 8000"}
THREADS=${THREADS:-"1 2 4 8 12 16 24 32 40 48"}
REPS=${REPS:-3}
IMPLS=${IMPLS:-"pthreads omp"}
TAG=${SLURM_JOB_ID:-local}
CSV=results/threads-$TAG.csv
LOG=results/threads-$TAG.out

export OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
make -s || exit 1
print_env >"$LOG"
csv_header >"$CSV"

for n in $N_LIST; do
    for t in $THREADS; do
        for rep in $(seq "$REPS"); do
            for impl in $IMPLS; do
                case $impl in
                pthreads) run_case "$CSV" "$rep" bin/gauss_pthreads -t "$t" --pin --gen "$n" ;;
                omp) run_case "$CSV" "$rep" env OMP_NUM_THREADS="$t" bin/gauss_omp -t "$t" --gen "$n" ;;
                esac
            done
        done
    done
done
echo "Готово: $CSV"
