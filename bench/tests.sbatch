#!/bin/bash
# Проверка корректности всех 4 реализаций на тестовом наборе (1..8 потоков/процессов).
#   sbatch bench/tests.sbatch            (из корня проекта)
#SBATCH --job-name=gauss-tests
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=results/tests-%j.log
##SBATCH --partition=<раздел>
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source bench/env.sh
make -s || exit 1
# потокам pthreads/OpenMP нужен доступ ко всем 8 выделенным ядрам
export OMP_PROC_BIND=false
MPIRUN="${MPIRUN/--bind-to core/--bind-to none}" tests/run_tests.sh
cp tests/out/summary.md "results/tests-${SLURM_JOB_ID:-local}.md"
