# Решение СЛАУ с заполненной матрицей методом Гаусса: pthreads, OpenMP, MPI, Python + MPI

Метод Гаусса с выбором главного элемента по столбцу в четырёх реализациях,
набор тестов с эталоном (NumPy/LAPACK и MATLAB), скрипты замеров для
суперкомпьютера (Slurm) и отчёт. Отчёт: [REPORT.md](REPORT.md).

| Реализация | Файл | Запуск |
|---|---|---|
| C + pthreads | [src/gauss_pthreads.c](src/gauss_pthreads.c) | `bin/gauss_pthreads -t 8 --gen 4000` |
| C + OpenMP | [src/gauss_omp.c](src/gauss_omp.c) | `OMP_NUM_THREADS=8 bin/gauss_omp --gen 4000` |
| C + MPI | [src/gauss_mpi.c](src/gauss_mpi.c) | `mpirun -np 8 bin/gauss_mpi --gen 4000` |
| Python + MPI | [python/gauss_mpi.py](python/gauss_mpi.py) | `mpirun -np 8 python3 python/gauss_mpi.py --gen 4000` |

## Структура

```
src/          C: общий модуль common.c/h и три реализации
python/       Python + mpi4py + NumPy
tests/        make_tests.py (набор и эталон), run_tests.sh (прогон), check.py (сверка),
              fake_mpirun.py (проверка Python-версии без MPI)
matlab/       модель алгоритма и эталон в MATLAB/Octave
bench/        env.sh (модули кластера), *.sbatch (замеры и тесты), make_report.py (таблицы и графики)
results/      CSV и логи замеров
report/img/   графики для отчёта
demo.sh       прогон всех 4 реализаций для скринкаста
```

## Параметры программ

Все четыре программы принимают одинаковые параметры:

```
--gen N [--seed S]   случайная система N x N, a_ij в [-1, 1), точное решение x_i = 1 + (i mod 10)/10
--input FILE         система из файла: int64 n, A по строкам (float64), b (little-endian)
--output FILE        записать решение: int64 n, x
--block B            блок обратного хода (по умолчанию 64)
--no-check           не считать невязку
-t T, --pin          число потоков и привязка к ядрам (pthreads, OpenMP)
```

Каждая программа печатает строку для скриптов:

```
RESULT impl=mpi n=4000 p=8 time=1.234567 gflops=34.6 resid=1.2e-17 hpl=2.1e-02 err=3.4e-13 status=ok
```

- `time`: время прямого и обратного хода без генерации матрицы;
- `resid`: относительная невязка ||Ax-b|| / (||A|| ||x|| + ||b||);
- `hpl`: критерий HPL resid/(n eps), должен быть < 16;
- `err`: ||x - x_true|| / ||x_true|| (только для `--gen`).

Если матрица вырождена, программа сообщает об этом и завершается с кодом 2.

## На суперкомпьютере

```bash
# 1. Окружение: поправить модули и команду MPI под кластер
vim bench/env.sh
source bench/env.sh
python3 -c "import numpy, mpi4py"      # если mpi4py нет: python3 -m pip install --user mpi4py

# 2. Сборка (лучше на счётном узле: в Makefile стоит -march=native)
srun -N1 make -B                        # или make ARCH=

# 3. Тесты: 4 реализации x P = 1, 2, 3, 4, 8 x 20 тестов
sbatch bench/tests.sbatch               # итог в results/tests-<job>.md

# 4. Замеры
sbatch bench/threads.sbatch             # pthreads и OpenMP, 1..48 потоков
sbatch -N 4 bench/mpi.sbatch            # C+MPI и Python+MPI, 1..112 процессов (узлов на 112 ядер)

# 5. Таблицы и графики в REPORT.md
python3 bench/make_report.py

# 6. Скринкаст
salloc -N1 --exclusive -t 00:30:00
./demo.sh
```

Размеры и списки потоков/процессов задаются переменными: `N_LIST`, `THREADS`,
`PROCS`, `REPS`, например `N_LIST="8000" REPS=1 sbatch bench/threads.sbatch`.

## Проверка без кластера

```bash
python3 tests/make_tests.py
IMPLS=py PY_MPIRUN="python3 tests/fake_mpirun.py -np" tests/run_tests.sh
```

`fake_mpirun.py` запускает P экземпляров Python-версии в потоках одного
интерпретатора, коллективные операции работают через общий барьер. Время при
этом смысла не имеет, проверяется только логика: распределение строк, выбор
главного элемента, блочный обратный ход.

В MATLAB или Octave (из папки `matlab/`):

```matlab
make_tests                        % тесты и эталон A\b в matlab/data
run_model                         % модель алгоритма против A\b
run_model('../tests/data', 64, 8) % то же на NumPy-наборе
check_results('data', '../tests/out_matlab')  % сверка решений программ
```

Чтобы прогнать программы на наборе MATLAB, скопируйте `matlab/data` на кластер и запустите
`DATA=matlab/data OUT=tests/out_matlab tests/run_tests.sh`.
