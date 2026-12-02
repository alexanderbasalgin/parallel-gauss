# Окружение на суперкомпьютере: подгружается всеми скриптами замеров и demo.sh.
# ПОПРАВЬТЕ под свой кластер (список модулей: module avail).
#
# Нужны: gcc с OpenMP, MPI (OpenMPI / MPICH / Intel MPI), python3 с numpy и mpi4py.
# Если mpi4py нет, его можно поставить себе собранным с MPI кластера:
#   module load <mpi>; python3 -m pip install --user --no-binary=mpi4py mpi4py

# module purge
# module load compiler/gcc
# module load mpi/openmpi
# module load python/3

# Команда запуска MPI-программы с числом процессов в конце.
# OpenMPI:            "mpirun --bind-to core --map-by core -np"
# Slurm (srun):       "srun --cpu-bind=cores -n"
# Intel MPI / MPICH:  "mpirun -np"
export MPIRUN=${MPIRUN:-"mpirun --bind-to core --map-by core -np"}
export PYTHON=${PYTHON:-python3}

# Один поток BLAS на MPI-процесс (NumPy в Python-версии), иначе ядра будут
# перегружены лишними потоками OpenBLAS/MKL.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
