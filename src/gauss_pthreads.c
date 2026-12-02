/*
 * Метод Гаусса с выбором главного элемента по столбцу: C + POSIX threads.
 *
 * Схема распараллеливания (такая же, как в MPI-версиях):
 *   - физическая строка r принадлежит потоку r mod T (циклическое распределение)
 *     и все шаги обновляется только им, поэтому строка остаётся в кэше и
 *     NUMA-памяти «своего» ядра (поток сам выделяет и заполняет свои строки);
 *   - на шаге k каждый поток ищет максимум |a_rk| среди своих ещё не
 *     использованных строк и пишет кандидата в общий массив;
 *   - после барьера все потоки одинаково выбирают глобальный главный элемент
 *     (при равенстве - строку с меньшим номером), владелец помечает строку
 *     как использованную, и каждый поток вычитает ведущую строку из своих.
 *   Строки физически не переставляются: перестановку задаёт массив piv[k].
 *   Массив кандидатов двойной (по чётности k), поэтому на шаг нужен только
 *   один барьер: поток может записать кандидата шага k+1, пока другой ещё
 *   читает кандидатов шага k.
 *   - обратный ход блочный: поток 0 решает диагональный блок B x B,
 *     затем все потоки обновляют правые части своих строк (2 барьера на блок).
 */
#define _GNU_SOURCE
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common.h"

typedef struct {
    double v;
    long r;
    char pad[64 - sizeof(double) - sizeof(long)]; /* против ложного разделения */
} cand_t;

typedef struct {
    const opts_t *o;
    long n;
    int T;
    int fd;
    uint64_t smix;
    double **rowp;    /* физические строки, каждая n+1 чисел */
    long *piv;        /* piv[k] - строка, выбранная на шаге k */
    double *x;
    double *Tblk;     /* буфер диагонального блока B*(B+1) */
    cand_t *cand[2];
    double *amax;     /* max|a_ij| по строкам потока */
    resid_acc_t *racc;
    pthread_barrier_t bar;
    int *cpus;
    int ncpus;
    int singular;
    long singular_step;
    double t_solve;
} shared_t;

typedef struct {
    shared_t *S;
    int tid;
} targ_t;

static void die_alloc(void)
{
    fprintf(stderr, "Не хватило памяти\n");
    exit(1);
}

static void *worker(void *arg)
{
    targ_t *ta = arg;
    shared_t *S = ta->S;
    const int tid = ta->tid, T = S->T;
    const long n = S->n;
    const int B = S->o->block;

    if (S->o->pin && S->ncpus > 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(S->cpus[tid % S->ncpus], &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }

    /* Свои строки: r = tid, tid+T, ... Список own[] упорядочен так:
     * own[0..nused-1] - уже использованные как ведущие (в порядке шагов),
     * own[nused..nloc-1] - ещё активные. */
    const long nloc = n > tid ? (n - tid + T - 1) / T : 0;
    long *own = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(long));
    long *lstep = malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(long));
    if (!own || !lstep) die_alloc();

    double amax = 0.0;
    for (long q = 0; q < nloc; q++) {
        long r = tid + q * T;
        own[q] = r;
        S->rowp[r] = malloc((size_t)(n + 1) * sizeof(double)); /* first touch в своём потоке */
        if (!S->rowp[r]) die_alloc();
        if (load_row(S->o, S->fd, S->smix, r, S->rowp[r])) {
            fprintf(stderr, "Ошибка чтения строки %ld\n", r);
            exit(1);
        }
        for (long j = 0; j < n; j++)
            if (fabs(S->rowp[r][j]) > amax) amax = fabs(S->rowp[r][j]);
    }
    S->amax[tid] = amax;
    pthread_barrier_wait(&S->bar);

    double gmax = 0.0;
    for (int t = 0; t < T; t++)
        if (S->amax[t] > gmax) gmax = S->amax[t];
    const double tol = (double)n * DBL_EPSILON * gmax; /* порог вырожденности */

    double t0 = 0.0;
    if (tid == 0) t0 = wtime();

    /* ---------------- прямой ход ---------------- */
    long nused = 0;
    int sing = 0;
    for (long k = 0; k < n; k++) {
        double bv = -1.0;
        long br = LONG_MAX, bq = -1;
        for (long q = nused; q < nloc; q++) {
            double v = fabs(S->rowp[own[q]][k]);
            if (v > bv || (v == bv && own[q] < br)) {
                bv = v;
                br = own[q];
                bq = q;
            }
        }
        cand_t *c = S->cand[k & 1];
        c[tid].v = bv;
        c[tid].r = br;
        pthread_barrier_wait(&S->bar);

        double V = -1.0;
        long p = LONG_MAX;
        for (int t = 0; t < T; t++)
            if (c[t].v > V || (c[t].v == V && c[t].r < p)) {
                V = c[t].v;
                p = c[t].r;
            }
        if (!(V > tol)) { /* все потоки видят одно и то же и выходят на одном шаге */
            sing = 1;
            if (tid == 0) {
                S->singular = 1;
                S->singular_step = k;
            }
            break;
        }
        if (tid == 0) S->piv[k] = p;
        if (p % T == tid) {
            if (own[bq] != p) { /* не должно случаться */
                fprintf(stderr, "Внутренняя ошибка: поток %d, шаг %ld\n", tid, k);
                exit(1);
            }
            own[bq] = own[nused];
            own[nused] = p;
            lstep[nused] = k;
            nused++;
        }
        const double *pr = S->rowp[p];
        const double pk = pr[k];
        for (long q = nused; q < nloc; q++) {
            double *row = S->rowp[own[q]];
            const double l = row[k] / pk;
            for (long j = k + 1; j <= n; j++) row[j] -= l * pr[j];
        }
    }
    pthread_barrier_wait(&S->bar);

    /* ---------------- обратный ход ---------------- */
    if (!sing) {
        long lim = nloc; /* own[0..lim-1] - строки с номером шага < k1 */
        for (long k1 = n; k1 > 0; k1 -= B) {
            const long k0 = k1 > B ? k1 - B : 0;
            const int m = (int)(k1 - k0);
            if (tid == 0) {
                for (long k = k0; k < k1; k++) {
                    const double *row = S->rowp[S->piv[k]];
                    double *t = S->Tblk + (size_t)(k - k0) * (m + 1);
                    memcpy(t, row + k0, (size_t)m * sizeof(double));
                    t[m] = row[n];
                }
                tri_solve(S->Tblk, m, S->x + k0);
            }
            pthread_barrier_wait(&S->bar);
            while (lim > 0 && lstep[lim - 1] >= k0) lim--;
            const double *xb = S->x;
            for (long q = 0; q < lim; q++) {
                double *row = S->rowp[own[q]];
                double s = 0.0;
                for (long j = k0; j < k1; j++) s += row[j] * xb[j];
                row[n] -= s;
            }
            pthread_barrier_wait(&S->bar);
        }
        if (tid == 0) S->t_solve = wtime() - t0;

        /* проверка невязки по исходной матрице (вне замера времени) */
        if (S->o->check) {
            double *scratch = malloc((size_t)(n + 1) * sizeof(double));
            if (!scratch) die_alloc();
            resid_init(&S->racc[tid]);
            for (long r = tid; r < n; r += T)
                if (resid_row(S->o, S->fd, S->smix, r, S->x, scratch, &S->racc[tid])) {
                    fprintf(stderr, "Ошибка чтения строки %ld\n", r);
                    exit(1);
                }
            free(scratch);
        }
    }
    free(own);
    free(lstep);
    return NULL;
}

int main(int argc, char **argv)
{
    opts_t o;
    int fd = -1;
    if (parse_opts(argc, argv, &o, 1, 1)) return 1;
    if (setup_input(&o, &fd, 1)) return 1;
    const long n = o.n;
    int T = o.threads > 0 ? o.threads : (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (T < 1) T = 1;

    shared_t S;
    memset(&S, 0, sizeof S);
    S.o = &o;
    S.n = n;
    S.T = T;
    S.fd = fd;
    S.smix = seed_mix(o.seed);
    S.rowp = calloc((size_t)n, sizeof(double *));
    S.piv = malloc((size_t)n * sizeof(long));
    S.x = malloc((size_t)n * sizeof(double));
    S.Tblk = malloc((size_t)o.block * (o.block + 1) * sizeof(double));
    S.amax = malloc((size_t)T * sizeof(double));
    S.racc = calloc((size_t)T, sizeof(resid_acc_t));
    if (posix_memalign((void **)&S.cand[0], 64, (size_t)T * sizeof(cand_t)) ||
        posix_memalign((void **)&S.cand[1], 64, (size_t)T * sizeof(cand_t)))
        die_alloc();
    if (!S.rowp || !S.piv || !S.x || !S.Tblk || !S.amax || !S.racc) die_alloc();
    pthread_barrier_init(&S.bar, NULL, (unsigned)T);

    if (o.pin) { /* список ядер, выделенных процессу (например, Slurm) */
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof set, &set) == 0) {
            S.cpus = malloc(CPU_SETSIZE * sizeof(int));
            for (int c = 0; c < CPU_SETSIZE; c++)
                if (CPU_ISSET(c, &set)) S.cpus[S.ncpus++] = c;
        }
    }

    pthread_t *th = malloc((size_t)T * sizeof(pthread_t));
    targ_t *args = malloc((size_t)T * sizeof(targ_t));
    if (!th || !args) die_alloc();
    for (int t = 0; t < T; t++) {
        args[t].S = &S;
        args[t].tid = t;
        if (t > 0 && pthread_create(&th[t], NULL, worker, &args[t])) {
            fprintf(stderr, "Не создать поток %d\n", t);
            return 1;
        }
    }
    worker(&args[0]); /* главный поток работает как поток 0 */
    for (int t = 1; t < T; t++) pthread_join(th[t], NULL);

    int rc = 0;
    if (S.singular) {
        printf("Матрица вырождена (нет ненулевого главного элемента на шаге %ld)\n", S.singular_step);
        print_result("pthreads", n, T, 0.0, NAN, NAN, NAN, "singular");
        rc = 2;
    } else {
        double resid = NAN, hpl = NAN;
        if (o.check) {
            resid_acc_t acc;
            resid_init(&acc);
            for (int t = 0; t < T; t++) resid_merge(&acc, &S.racc[t]);
            resid_finish(n, &acc, S.x, &resid, &hpl);
        }
        print_result("pthreads", n, T, S.t_solve, resid, hpl, err_vs_true(&o, S.x), "ok");
        if (o.output && write_vector(o.output, n, S.x)) rc = 1;
    }

    pthread_barrier_destroy(&S.bar);
    for (long r = 0; r < n; r++) free(S.rowp[r]);
    free(S.rowp);
    free(S.piv);
    free(S.x);
    free(S.Tblk);
    free(S.amax);
    free(S.racc);
    free(S.cand[0]);
    free(S.cand[1]);
    free(S.cpus);
    free(th);
    free(args);
    if (fd >= 0) close(fd);
    return rc;
}
