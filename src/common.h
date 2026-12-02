/*
 * Общая часть всех C-реализаций: параметры запуска, генерация и чтение
 * матрицы, решение диагонального блока при обратном ходе, проверка невязки.
 *
 * Хранение: каждая строка расширенной матрицы занимает n+1 чисел double,
 * row[0..n-1] - коэффициенты A, row[n] - правая часть b.
 *
 * Формат файла системы (little-endian):
 *   int64 n; double A[n][n] по строкам; double b[n]
 * Формат файла решения:
 *   int64 n; double x[n]
 */
#ifndef GAUSS_COMMON_H
#define GAUSS_COMMON_H

#include <stdint.h>

typedef struct {
    long n;             /* размер системы */
    int gen;            /* 1 - матрица генерируется, 0 - читается из файла */
    uint64_t seed;      /* зерно генератора */
    const char *input;  /* файл системы */
    const char *output; /* куда записать x (необязательно) */
    int threads;        /* число потоков (pthreads, OpenMP); 0 - по умолчанию */
    int block;          /* размер блока обратного хода */
    int check;          /* проверять невязку после решения */
    int pin;            /* привязать потоки к ядрам (pthreads) */
} opts_t;

/* Разбор аргументов. allow_threads = 0 для MPI (там число процессов задаёт mpirun).
 * verbose = 0 - не печатать ошибки (ненулевые ранги MPI).
 * Возвращает 0 при успехе. */
int parse_opts(int argc, char **argv, opts_t *o, int allow_threads, int verbose);

/* Для режима --input открывает файл и читает n. Для --gen возвращает fd = -1.
 * Возвращает 0 при успехе. */
int setup_input(opts_t *o, int *fd, int verbose);

/* Детерминированный генератор: элемент a_ij равномерно распределён в [-1, 1).
 * Значение зависит только от (seed, i, j), поэтому любой поток или процесс
 * может сгенерировать свои строки без обмена данными. Та же функция есть
 * в python/gauss_mpi.py и tests/make_tests.py. */
uint64_t seed_mix(uint64_t seed);
double gen_elem(uint64_t smix, long i, long j);
double xtrue_elem(long i); /* точное решение для режима --gen */

/* Загружает исходную строку i расширенной матрицы (n+1 чисел).
 * В режиме --gen b_i = sum_j a_ij * xtrue_j. Возвращает 0 при успехе. */
int load_row(const opts_t *o, int fd, uint64_t smix, long i, double *row);

/* Решает верхнетреугольную систему m x m. T хранится по строкам, в строке
 * m+1 чисел: m коэффициентов и правая часть. Ответ пишется в x[0..m-1].
 * Одна и та же функция во всех реализациях, чтобы порядок операций совпадал. */
void tri_solve(const double *T, int m, double *x);

/* Накопитель для проверки невязки r = Ax - b по исходной матрице. */
typedef struct {
    double r; /* max |r_i| */
    double a; /* max_i sum_j |a_ij|  (норма ||A||_inf) */
    double b; /* max |b_i| */
} resid_acc_t;

void resid_init(resid_acc_t *acc);
/* Добавляет строку i. scratch - буфер на n+1 чисел. */
int resid_row(const opts_t *o, int fd, uint64_t smix, long i, const double *x,
              double *scratch, resid_acc_t *acc);
void resid_merge(resid_acc_t *dst, const resid_acc_t *src);
/* resid = ||r|| / (||A|| ||x|| + ||b||), hpl = resid / (n * eps) (критерий HPL: < 16) */
void resid_finish(long n, const resid_acc_t *acc, const double *x, double *resid, double *hpl);
/* ||x - xtrue|| / ||xtrue|| в режиме --gen, иначе NaN */
double err_vs_true(const opts_t *o, const double *x);

int write_vector(const char *path, long n, const double *x);
double wtime(void);

/* Печатает итоговую строку, которую разбирают скрипты замеров:
 * RESULT impl=... n=... p=... time=... gflops=... resid=... hpl=... err=... status=... */
void print_result(const char *impl, long n, int p, double t, double resid,
                  double hpl, double err, const char *status);

#endif
