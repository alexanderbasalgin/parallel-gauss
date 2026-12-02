# Сборка трёх C-реализаций. Python-версия (python/gauss_mpi.py) сборки не требует.
#
#   make                      - собрать всё
#   make ARCH=                - без -march=native (если узел сборки и счётные узлы разные)
#   make CC=icx MPICC=mpiicx  - другие компиляторы
#
# -march=native оптимизирует под процессор той машины, где идёт сборка.
# Если процессор на счётных узлах другой, собирайте на счётном узле
# (srun -N1 make -B) или с ARCH= .

CC     ?= gcc
MPICC  ?= mpicc
ARCH   ?= -march=native
CFLAGS ?= -O3 $(ARCH) -std=gnu11 -Wall -Wextra
LDLIBS  = -lm

BIN    = bin
COMMON = src/common.c src/common.h

all: $(BIN)/gauss_pthreads $(BIN)/gauss_omp $(BIN)/gauss_mpi

$(BIN):
	mkdir -p $(BIN)

$(BIN)/gauss_pthreads: src/gauss_pthreads.c $(COMMON) | $(BIN)
	$(CC) $(CFLAGS) -pthread -o $@ src/gauss_pthreads.c src/common.c $(LDLIBS)

$(BIN)/gauss_omp: src/gauss_omp.c $(COMMON) | $(BIN)
	$(CC) $(CFLAGS) -fopenmp -o $@ src/gauss_omp.c src/common.c $(LDLIBS)

$(BIN)/gauss_mpi: src/gauss_mpi.c $(COMMON) | $(BIN)
	$(MPICC) $(CFLAGS) -o $@ src/gauss_mpi.c src/common.c $(LDLIBS)

clean:
	rm -rf $(BIN)

.PHONY: all clean
