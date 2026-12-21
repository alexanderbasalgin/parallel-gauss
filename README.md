# Решение СЛАУ методом Гаусса: pthreads, OpenMP, MPI, Python + MPI

Лабораторная работа по параллельному программированию, вариант 4: решение системы линейных
уравнений с заполненной матрицей методом исключения Гаусса с выбором главного элемента.
Отчёт с результатами замеров: [REPORT.md](REPORT.md), запись запуска: [report/screencast.mp4](report/screencast.mp4).

| Реализация | Файл |
|---|---|
| C + pthreads | [src/gauss_pthreads.c](src/gauss_pthreads.c) |
| C + OpenMP | [src/gauss_omp.c](src/gauss_omp.c) |
| C + MPI | [src/gauss_mpi.c](src/gauss_mpi.c) |
| Python + MPI | [python/gauss_mpi.py](python/gauss_mpi.py) |

```
src/       реализации на C и общий модуль common.c
python/    реализация на Python (mpi4py, NumPy)
tests/     генератор тестов с эталоном, прогон и проверка
matlab/    модель алгоритма и эталон в MATLAB
bench/     окружение кластера, задания Slurm, графики
results/   результаты тестов и замеров на суперкомпьютере
report/    графики и запись запуска
demo.sh    запуск всех четырёх реализаций
```

## Сборка и запуск

```bash
make
bin/gauss_pthreads -t 8 --gen 4000
OMP_NUM_THREADS=8 bin/gauss_omp --gen 4000
mpirun -np 8 bin/gauss_mpi --gen 4000
mpirun -np 8 python3 python/gauss_mpi.py --gen 4000
```

Параметры у всех программ одинаковые: `--gen N` (случайная система N × N с известным решением)
или `--input FILE` (система из файла), `--output FILE` (записать решение), `-t T` и `--pin`
(число потоков и привязка к ядрам). Программа печатает строку `RESULT` с временем, невязкой и
ошибкой решения. Для вырожденной матрицы код возврата 2.

## Запуск на суперкомпьютере

Раздел cascade, модули подключаются в [bench/env.sh](bench/env.sh).

```bash
source bench/env.sh
python3 -m pip install --user numpy
python3 -m pip install --user --no-binary=mpi4py mpi4py

sbatch bench/tests.sbatch                              # тесты: 4 реализации × P = 1, 2, 3, 4, 8
sbatch bench/threads.sbatch                            # pthreads и OpenMP, 1-48 потоков
IMPLS=mpi sbatch bench/mpi.sbatch                      # C + MPI, 1-112 процессов
IMPLS=py N_LIST="2000 4000" sbatch bench/mpi.sbatch    # Python + MPI
python3 bench/make_report.py                           # графики и results/summary.md
```

Запись запуска делалась на выделенном узле:

```bash
salloc -N1 -p cascade --exclusive -t 00:30:00
ssh <узел>
cd parallel-gauss && ./demo.sh
```

## Тесты

```bash
python3 tests/make_tests.py     # 20 тестов и эталон numpy.linalg.solve в tests/data
tests/run_tests.sh              # все реализации при P = 1, 2, 3, 4, 8 и сверка с эталоном
```

В MATLAB (из папки `matlab/`): `make_tests` строит тесты и эталон `A\b`, `run_model` сверяет
модель алгоритма с эталоном, `check_results('data', '../tests/out_matlab')` проверяет решения программ.
