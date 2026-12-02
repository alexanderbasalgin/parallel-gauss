/*
 * Метод Гаусса с выбором главного элемента по столбцу: C + OpenMP.
 *
 * Классическая схема для общей памяти:
 *   - одна параллельная область на весь расчёт (потоки не создаются заново);
 *   - на шаге k один поток (omp single) находит главный элемент и меняет
 *     местами указатели на строки k и p (обмен O(1), данные не копируются);
 *   - строки k+1..n-1 обновляются параллельно (omp for, static);
 *   - неявные барьеры после single и после for - 2 барьера на шаг.
 * Обратный ход блочный: single решает диагональный блок, omp for обновляет
 * правые части строк выше блока.
 * При равных |a_ik| выбирается строка с меньшим исходным номером, как в
 * pthreads- и MPI-версиях, поэтому последовательность главных элементов
 * во всех реализациях одинакова.
 */
#define _GNU_SOURCE
#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common.h"

int main(int argc, char **argv)
{
    opts_t o;
    int fd = -1;
    if (parse_opts(argc, argv, &o, 1, 1)) return 1;
    if (setup_input(&o, &fd, 1)) return 1;
    const long n = o.n;
    const int B = o.block;
    if (o.threads > 0) omp_set_num_threads(o.threads);
    const int T = omp_get_max_threads();
    const uint64_t smix = seed_mix(o.seed);

    double **A = malloc((size_t)n * sizeof(double *)); /* A[i] - i-я строка в текущем порядке */
    long *orig = malloc((size_t)n * sizeof(long));     /* исходный номер строки A[i] */
    double *x = malloc((size_t)n * sizeof(double));
    double *Tblk = malloc((size_t)B * (B + 1) * sizeof(double));
    if (!A || !orig || !x || !Tblk) {
        fprintf(stderr, "Не хватило памяти\n");
        return 1;
    }

    /* Заполнение параллельно, чтобы страницы легли в память ближе к потокам */
    double amax = 0.0;
    int load_err = 0;
#pragma omp parallel for schedule(static) reduction(max : amax) reduction(| : load_err)
    for (long i = 0; i < n; i++) {
        A[i] = malloc((size_t)(n + 1) * sizeof(double));
        orig[i] = i;
        if (!A[i] || load_row(&o, fd, smix, i, A[i])) {
            load_err = 1;
            continue;
        }
        for (long j = 0; j < n; j++)
            if (fabs(A[i][j]) > amax) amax = fabs(A[i][j]);
    }
    if (load_err) {
        fprintf(stderr, "Ошибка загрузки матрицы\n");
        return 1;
    }
    const double tol = (double)n * DBL_EPSILON * amax;

    int singular = 0;
    long singular_step = -1;
    const double t0 = omp_get_wtime();

#pragma omp parallel
    {
        /* ---------------- прямой ход ---------------- */
        for (long k = 0; k < n; k++) {
#pragma omp single
            {
                double V = -1.0;
                long p = k;
                for (long i = k; i < n; i++) {
                    double v = fabs(A[i][k]);
                    if (v > V || (v == V && orig[i] < orig[p])) {
                        V = v;
                        p = i;
                    }
                }
                if (!(V > tol)) {
                    singular = 1;
                    singular_step = k;
                } else if (p != k) {
                    double *tr = A[k];
                    A[k] = A[p];
                    A[p] = tr;
                    long to = orig[k];
                    orig[k] = orig[p];
                    orig[p] = to;
                }
            } /* неявный барьер */
            if (singular) break; /* все потоки выходят на одном и том же шаге */

            const double *pr = A[k];
            const double pk = pr[k];
#pragma omp for schedule(static)
            for (long i = k + 1; i < n; i++) {
                double *row = A[i];
                const double l = row[k] / pk;
                for (long j = k + 1; j <= n; j++) row[j] -= l * pr[j];
            } /* неявный барьер */
        }

        /* ---------------- обратный ход ---------------- */
        if (!singular) {
            for (long k1 = n; k1 > 0; k1 -= B) {
                const long k0 = k1 > B ? k1 - B : 0;
                const int m = (int)(k1 - k0);
#pragma omp single
                {
                    for (long k = k0; k < k1; k++) {
                        double *t = Tblk + (size_t)(k - k0) * (m + 1);
                        memcpy(t, A[k] + k0, (size_t)m * sizeof(double));
                        t[m] = A[k][n];
                    }
                    tri_solve(Tblk, m, x + k0);
                }
#pragma omp for schedule(static)
                for (long i = 0; i < k0; i++) {
                    double *row = A[i];
                    double s = 0.0;
                    for (long j = k0; j < k1; j++) s += row[j] * x[j];
                    row[n] -= s;
                }
            }
        }
    }
    const double t_solve = omp_get_wtime() - t0;

    int rc = 0;
    if (singular) {
        printf("Матрица вырождена (нет ненулевого главного элемента на шаге %ld)\n", singular_step);
        print_result("omp", n, T, 0.0, NAN, NAN, NAN, "singular");
        rc = 2;
    } else {
        double resid = NAN, hpl = NAN;
        if (o.check) {
            resid_acc_t acc;
            resid_init(&acc);
            int err = 0;
#pragma omp parallel reduction(| : err)
            {
                resid_acc_t my;
                resid_init(&my);
                double *scratch = malloc((size_t)(n + 1) * sizeof(double));
                if (!scratch) err = 1;
#pragma omp for schedule(static)
                for (long i = 0; i < n; i++)
                    if (scratch && resid_row(&o, fd, smix, i, x, scratch, &my)) err |= 1;
#pragma omp critical
                resid_merge(&acc, &my);
                free(scratch);
            }
            if (err) {
                fprintf(stderr, "Ошибка при проверке невязки\n");
                return 1;
            }
            resid_finish(n, &acc, x, &resid, &hpl);
        }
        print_result("omp", n, T, t_solve, resid, hpl, err_vs_true(&o, x), "ok");
        if (o.output && write_vector(o.output, n, x)) rc = 1;
    }

    for (long i = 0; i < n; i++) free(A[i]);
    free(A);
    free(orig);
    free(x);
    free(Tblk);
    if (fd >= 0) close(fd);
    return rc;
}
