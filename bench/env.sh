# Окружение на суперкомпьютере: подгружается всеми скриптами замеров и demo.sh.
# ПОПРАВЬТЕ под свой кластер (список модулей: module avail).
#
# Нужны: gcc с OpenMP, MPI (OpenMPI / MPICH / Intel MPI), python3 с numpy и mpi4py.
# Если mpi4py нет, его можно поставить себе собранным с MPI кластера:
#   module load <mpi>; python3 -m pip install --user --no-binary=mpi4py mpi4py

# Суперкомпьютер СПбПУ (login1.hpc.spbstu.ru), раздел cascade:
# 2 x Xeon Platinum 8268, 48 ядер (96 с HT), 192 ГБ на узел.
# В неинтерактивной оболочке команды module может не быть: подключаем её сами.
if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
        [ -f "$f" ] && source "$f" && break
    done
fi
module purge
# mpi/openmpi/4.1.8/gcc/11 на кластере без mpicc и mpirun (папка bin пустая), берём 4.1.6
module load compiler/gcc/11 mpi/openmpi/4.1.6/gcc/11 python/3.12
# старый драйвер InfiniBand (openib) на узлах не грузится и засоряет вывод предупреждениями;
# InfiniBand работает через UCX (модуль library/ucx подгружается вместе с OpenMPI)
export OMPI_MCA_btl=^openib

# Команда запуска MPI-программы с числом процессов в конце.
# OpenMPI:            "mpirun --bind-to core --map-by core -np"
# Slurm (srun):       "srun --cpu-bind=cores -n"
# Intel MPI / MPICH:  "mpirun -np"
export MPIRUN=${MPIRUN:-"mpirun --bind-to core --map-by core -np"}
export PYTHON=${PYTHON:-python3}

# Один поток BLAS на MPI-процесс (NumPy в Python-версии), иначе ядра будут
# перегружены лишними потоками OpenBLAS/MKL.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
