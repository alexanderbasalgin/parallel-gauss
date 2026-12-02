#!/usr/bin/env bash
# Прогон всех реализаций на тестовом наборе и проверка результатов.
#
#   tests/run_tests.sh
#
# Переменные окружения:
#   IMPLS="pthreads omp mpi py"   какие реализации проверять
#   PLIST="1 2 3 4 8"             числа потоков / процессов
#   MPIRUN="mpirun -np"           запуск C-MPI (в Slurm можно "srun -n")
#   PY_MPIRUN="$MPIRUN"           запуск Python-MPI
#   PYTHON=python3
#   BLOCK=16                      блок обратного хода (меньше - больше границ блоков)
#   DATA=tests/data OUT=tests/out
#
# Пример на суперкомпьютере (одна нода, 8 ядер):
#   sbatch -N1 -n8 -t 00:20:00 --wrap "tests/run_tests.sh"
# Проверка только Python-версии без MPI (имитация процессов потоками):
#   IMPLS=py PY_MPIRUN="python3 tests/fake_mpirun.py -np" tests/run_tests.sh
set -uo pipefail
cd "$(dirname "$0")/.."

IMPLS=${IMPLS:-"pthreads omp mpi py"}
PLIST=${PLIST:-"1 2 3 4 8"}
MPIRUN=${MPIRUN:-"mpirun -np"}
PY_MPIRUN=${PY_MPIRUN:-$MPIRUN}
PYTHON=${PYTHON:-python3}
BLOCK=${BLOCK:-16}
DATA=${DATA:-tests/data}
OUT=${OUT:-tests/out}

[ -f "$DATA/manifest.txt" ] || "$PYTHON" tests/make_tests.py "$DATA" || exit 1
rm -rf "$OUT"
mkdir -p "$OUT"
: >"$OUT/codes.txt"

cmd_for() { # impl p -> команда запуска
    case $1 in
    pthreads) echo "bin/gauss_pthreads -t $2" ;;
    omp) echo "env OMP_NUM_THREADS=$2 bin/gauss_omp -t $2" ;;
    mpi) echo "$MPIRUN $2 bin/gauss_mpi" ;;
    py) echo "$PY_MPIRUN $2 $PYTHON python/gauss_mpi.py" ;;
    *) echo "неизвестная реализация $1" >&2; exit 1 ;;
    esac
}

run_one() { # impl p test mode аргументы...
    local impl=$1 p=$2 test=$3 mode=$4
    shift 4
    local x="$OUT/${impl}_p${p}_${test}_${mode}.x.bin"
    # shellcheck disable=SC2046
    $(cmd_for "$impl" "$p") "$@" --block "$BLOCK" --output "$x" >>"$OUT/log.txt" 2>&1
    local code=$?
    echo "$impl $p $test $mode $code" >>"$OUT/codes.txt"
    printf '%-9s P=%-3s %-28s %-4s код %s\n' "$impl" "$p" "$test" "$mode" "$code"
}

for impl in $IMPLS; do
    for p in $PLIST; do
        while read -r name n expect tol gen; do
            [[ $name == \#* || -z $name ]] && continue
            echo "### $impl P=$p $name" >>"$OUT/log.txt"
            run_one "$impl" "$p" "$name" file --input "$DATA/$name.bin"
            if [ "$gen" != "-" ]; then # тот же тест через встроенный генератор
                run_one "$impl" "$p" "$name" gen --gen "${gen%%:*}" --seed "${gen##*:}"
            fi
        done <"$DATA/manifest.txt"
    done
done

echo
"$PYTHON" tests/check.py "$DATA" "$OUT"
