#!/usr/bin/env bash
# Демонстрация всех 4 реализаций (для записи скринкаста).
# Запускать на выделенном узле, например:
#   salloc -N1 -p cascade --exclusive -t 00:30:00; ssh <узел>
#   ./demo.sh                    # или N=4000 PLIST="1 4 16 48" ./demo.sh
set -uo pipefail
cd "$(dirname "$0")"
source bench/env.sh

N=${N:-3000}
PLIST=${PLIST:-"1 4 16 48"}
TEST=${TEST:-t13_random_1000}

hr() { printf '\n\033[1;36m==== %s ====\033[0m\n' "$*"; }
show() { printf '\033[1;33m$ %s\033[0m\n' "$*"; "$@"; }

hr "Узел и окружение"
hostname
lscpu | grep -E 'Model name|^CPU\(s\)|Socket' || true

hr "Сборка"
show make -B

[ -f tests/data/manifest.txt ] || show "$PYTHON" tests/make_tests.py >/dev/null

hr "Корректность: тест $TEST, сверка с эталоном LAPACK"
rm -rf tests/out_demo && mkdir -p tests/out_demo && : >tests/out_demo/codes.txt
for impl in pthreads omp mpi py; do
    x=tests/out_demo/${impl}_p4_${TEST}_file.x.bin
    case $impl in
    pthreads) cmd=(bin/gauss_pthreads -t 4) ;;
    omp) cmd=(env OMP_NUM_THREADS=4 bin/gauss_omp) ;;
    mpi) cmd=($MPIRUN 4 bin/gauss_mpi) ;;
    py) cmd=($MPIRUN 4 "$PYTHON" python/gauss_mpi.py) ;;
    esac
    show "${cmd[@]}" --input tests/data/$TEST.bin --output "$x"
    echo "$impl 4 $TEST file $?" >>tests/out_demo/codes.txt
done
"$PYTHON" tests/check.py tests/data tests/out_demo | sed -n '/По тестам/,$p'

hr "Время решения системы n=$N (матрица генерируется, x_i = 1 + (i mod 10)/10)"
export OMP_PROC_BIND=close OMP_PLACES=cores
for impl in pthreads omp mpi py; do
    for p in $PLIST; do
        case $impl in
        pthreads) cmd=(bin/gauss_pthreads -t "$p" --pin) ;;
        omp) cmd=(env OMP_NUM_THREADS="$p" bin/gauss_omp) ;;
        mpi) cmd=($MPIRUN "$p" bin/gauss_mpi) ;;
        py) cmd=($MPIRUN "$p" "$PYTHON" python/gauss_mpi.py) ;;
        esac
        show "${cmd[@]}" --gen "$N" | grep RESULT
    done
done
