/*
 * Метод Гаусса с выбором главного элемента по столбцу: C + MPI.
 *
 * Распределение данных: строка r хранится только у процесса r mod P
 * (одномерное циклическое распределение строк). Каждый процесс сам
 * генерирует или читает свои строки, вся матрица нигде не собирается.
 *
 * Шаг k прямого хода:
 *   1) локальный максимум |a_rk| по своим активным строкам;
 *   2) MPI_Allreduce(MPI_MAXLOC) по парам (|a_rk|, r): все процессы узнают
 *      главную строку p (при равенстве MAXLOC выбирает меньший номер);
 *   3) владелец p mod P рассылает её хвост a_p[k..n] (вместе с b_p) через
 *      MPI_Bcast, n-k+1 чисел;
 *   4) каждый процесс вычитает ведущую строку из своих активных строк.
 * Обмены на шаге: Allreduce 16 байт + Bcast 8(n-k+1) байт.
 *
 * Обратный ход блочный (блок B): владельцы кладут свои строки диагонального
 * блока в нулевой буфер B x (B+1), MPI_Allreduce(SUM) собирает блок у всех,
 * каждый процесс решает его сам и обновляет правые части своих строк.
 * Вместо n рассылок по одному числу получается n/B коллективных операций.
 */
#define _GNU_SOURCE
#include <float.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common.h"

static void fail(const char *msg)
{
    fprintf(stderr, "%s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    opts_t o;
    int fd = -1;
    int bad = parse_opts(argc, argv, &o, 0, rank == 0);
    if (!bad) bad = setup_input(&o, &fd, rank == 0);
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (bad) {
        MPI_Finalize();
        return 1;
    }
    const long n = o.n;
    const int B = o.block;
    const uint64_t smix = seed_mix(o.seed);
    if (n > INT_MAX - 1) fail("n слишком велико для MPI_DOUBLE_INT");

    /* Свои строки: r = rank, rank+P, ...; rowp[q] указывает на строку,
     * gidx[q] - её глобальный номер. rowp[0..nused-1] - использованные как
     * ведущие (в порядке шагов, шаг в lstep[q]), дальше - активные. */
    const long nloc = n > rank ? (n - rank + P - 1) / P : 0;
    const size_t nl = (size_t)(nloc > 0 ? nloc : 1);
    double *Aloc = malloc(nl * (size_t)(n + 1) * sizeof(double));
    double **rowp = malloc(nl * sizeof(double *));
    long *gidx = malloc(nl * sizeof(long));
    long *lstep = malloc(nl * sizeof(long));
    long *piv = malloc((size_t)n * sizeof(long));
    double *buf = malloc((size_t)(n + 1) * sizeof(double));
    double *x = malloc((size_t)n * sizeof(double));
    double *Tblk = malloc((size_t)B * (B + 1) * sizeof(double));
    if (!Aloc || !rowp || !gidx || !lstep || !piv || !buf || !x || !Tblk) fail("Не хватило памяти");

    double amax = 0.0;
    for (long q = 0; q < nloc; q++) {
        rowp[q] = Aloc + (size_t)q * (n + 1);
        gidx[q] = rank + q * P;
        if (load_row(&o, fd, smix, gidx[q], rowp[q])) fail("Ошибка чтения матрицы");
        for (long j = 0; j < n; j++)
            if (fabs(rowp[q][j]) > amax) amax = fabs(rowp[q][j]);
    }
    MPI_Allreduce(MPI_IN_PLACE, &amax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double tol = (double)n * DBL_EPSILON * amax;

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    /* ---------------- прямой ход ---------------- */
    struct {
        double v;
        int r;
    } in, out;
    long nused = 0;
    int singular = 0;
    long singular_step = -1;
    for (long k = 0; k < n; k++) {
        double bv = -1.0;
        long br = INT_MAX, bq = -1;
        for (long q = nused; q < nloc; q++) {
            double v = fabs(rowp[q][k]);
            if (v > bv || (v == bv && gidx[q] < br)) {
                bv = v;
                br = gidx[q];
                bq = q;
            }
        }
        in.v = bv;
        in.r = (int)br;
        MPI_Allreduce(&in, &out, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        if (!(out.v > tol)) {
            singular = 1;
            singular_step = k;
            break;
        }
        const long p = out.r;
        const int owner = (int)(p % P);
        piv[k] = p;

        double *prow; /* prow[0..n-k] = a_p[k..n] */
        if (rank == owner) {
            if (gidx[bq] != p) fail("Внутренняя ошибка: владелец не нашёл главную строку");
            double *tr = rowp[bq];
            rowp[bq] = rowp[nused];
            rowp[nused] = tr;
            gidx[bq] = gidx[nused];
            gidx[nused] = p;
            lstep[nused] = k;
            prow = rowp[nused] + k;
            nused++;
        } else {
            prow = buf;
        }
        MPI_Bcast(prow, (int)(n - k + 1), MPI_DOUBLE, owner, MPI_COMM_WORLD);

        const double pk = prow[0];
        for (long q = nused; q < nloc; q++) {
            double *row = rowp[q] + k; /* row[j-k] = a_rj */
            const double l = row[0] / pk;
            for (long j = 1; j <= n - k; j++) row[j] -= l * prow[j];
        }
    }

    /* ---------------- обратный ход ---------------- */
    if (!singular) {
        long lim = nloc; /* rowp[0..lim-1] - строки с номером шага < k1 */
        for (long k1 = n; k1 > 0; k1 -= B) {
            const long k0 = k1 > B ? k1 - B : 0;
            const int m = (int)(k1 - k0);
            const long hi = lim;
            while (lim > 0 && lstep[lim - 1] >= k0) lim--;
            memset(Tblk, 0, (size_t)m * (m + 1) * sizeof(double));
            for (long q = lim; q < hi; q++) { /* свои строки этого блока */
                double *t = Tblk + (size_t)(lstep[q] - k0) * (m + 1);
                memcpy(t, rowp[q] + k0, (size_t)m * sizeof(double));
                t[m] = rowp[q][n];
            }
            MPI_Allreduce(MPI_IN_PLACE, Tblk, m * (m + 1), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            tri_solve(Tblk, m, x + k0);
            for (long q = 0; q < lim; q++) {
                double *row = rowp[q];
                double s = 0.0;
                for (long j = k0; j < k1; j++) s += row[j] * x[j];
                row[n] -= s;
            }
        }
    }
    double t_solve = MPI_Wtime() - t0;
    MPI_Allreduce(MPI_IN_PLACE, &t_solve, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    int rc = 0;
    if (singular) {
        if (rank == 0) {
            printf("Матрица вырождена (нет ненулевого главного элемента на шаге %ld)\n", singular_step);
            print_result("mpi", n, P, 0.0, NAN, NAN, NAN, "singular");
        }
        rc = 2;
    } else {
        double resid = NAN, hpl = NAN;
        if (o.check) { /* невязка по исходным строкам, вне замера времени */
            resid_acc_t acc;
            resid_init(&acc);
            for (long r = rank; r < n; r += P) /* buf свободен - используем как scratch */
                if (resid_row(&o, fd, smix, r, x, buf, &acc)) fail("Ошибка чтения матрицы");
            double v[3] = {acc.r, acc.a, acc.b};
            MPI_Allreduce(MPI_IN_PLACE, v, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            acc.r = v[0];
            acc.a = v[1];
            acc.b = v[2];
            resid_finish(n, &acc, x, &resid, &hpl);
        }
        if (rank == 0) {
            print_result("mpi", n, P, t_solve, resid, hpl, err_vs_true(&o, x), "ok");
            if (o.output && write_vector(o.output, n, x)) rc = 1;
        }
    }

    free(Aloc);
    free(rowp);
    free(gidx);
    free(lstep);
    free(piv);
    free(buf);
    free(x);
    free(Tblk);
    if (fd >= 0) close(fd);
    MPI_Finalize();
    return rc;
}
