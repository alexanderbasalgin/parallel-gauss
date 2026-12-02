#define _GNU_SOURCE
#include "common.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <getopt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void usage(const char *prog, int allow_threads)
{
    fprintf(stderr,
            "Использование: %s %s(--gen N [--seed S] | --input FILE)\n"
            "               [--output FILE] [--block B] [--no-check]%s\n"
            "  --gen N       сгенерировать случайную систему N x N (x_i = 1 + (i mod 10)/10)\n"
            "  --seed S      зерно генератора (по умолчанию 1)\n"
            "  --input FILE  прочитать систему из файла (int64 n, A по строкам, b)\n"
            "  --output FILE записать решение (int64 n, x)\n"
            "  --block B     размер блока обратного хода (по умолчанию 64)\n"
            "  --no-check    не считать невязку после решения\n",
            prog, allow_threads ? "[-t THREADS] " : "", allow_threads ? " [--pin]" : "");
    if (allow_threads)
        fprintf(stderr,
                "  -t THREADS    число потоков\n"
                "  --pin         привязать потоки к ядрам из доступного набора\n");
}

int parse_opts(int argc, char **argv, opts_t *o, int allow_threads, int verbose)
{
    static const struct option longopts[] = {
        {"gen", required_argument, 0, 'g'},     {"seed", required_argument, 0, 's'},
        {"input", required_argument, 0, 'i'},   {"output", required_argument, 0, 'o'},
        {"threads", required_argument, 0, 't'}, {"block", required_argument, 0, 'b'},
        {"no-check", no_argument, 0, 'C'},      {"pin", no_argument, 0, 'P'},
        {"help", no_argument, 0, 'h'},          {0, 0, 0, 0}};

    memset(o, 0, sizeof(*o));
    o->seed = 1;
    o->block = 64;
    o->check = 1;
    o->n = -1;

    int c;
    opterr = verbose;
    while ((c = getopt_long(argc, argv, "t:b:o:h", longopts, NULL)) != -1) {
        switch (c) {
        case 'g': o->gen = 1; o->n = atol(optarg); break;
        case 's': o->seed = strtoull(optarg, NULL, 10); break;
        case 'i': o->input = optarg; break;
        case 'o': o->output = optarg; break;
        case 't':
            if (!allow_threads) goto bad;
            o->threads = atoi(optarg);
            break;
        case 'b': o->block = atoi(optarg); break;
        case 'C': o->check = 0; break;
        case 'P':
            if (!allow_threads) goto bad;
            o->pin = 1;
            break;
        case 'h':
        default: goto bad;
        }
    }
    if (optind != argc) goto bad;
    if (o->gen == (o->input != NULL)) goto bad; /* ровно один источник */
    if (o->gen && o->n <= 0) goto bad;
    if (o->block < 1) goto bad;
    if (allow_threads && o->threads < 0) goto bad;
    return 0;
bad:
    if (verbose) usage(argv[0], allow_threads);
    return 1;
}

int setup_input(opts_t *o, int *fd, int verbose)
{
    *fd = -1;
    if (o->gen) return 0;
    *fd = open(o->input, O_RDONLY);
    if (*fd < 0) {
        if (verbose) fprintf(stderr, "Не открыть %s: %s\n", o->input, strerror(errno));
        return 1;
    }
    int64_t n64 = 0;
    if (pread(*fd, &n64, sizeof n64, 0) != (ssize_t)sizeof n64 || n64 <= 0) {
        if (verbose) fprintf(stderr, "Неверный заголовок файла %s\n", o->input);
        return 1;
    }
    o->n = (long)n64;
    return 0;
}

/* splitmix64 - простой и хорошо перемешивающий хэш 64 -> 64 бита */
static inline uint64_t splitmix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t seed_mix(uint64_t seed) { return splitmix64(seed); }

double gen_elem(uint64_t smix, long i, long j)
{
    uint64_t key = ((uint64_t)i << 32) | (uint64_t)j;
    uint64_t h = splitmix64(key ^ smix);
    return (double)(h >> 11) * 0x1.0p-53 * 2.0 - 1.0;
}

double xtrue_elem(long i) { return 1.0 + (double)(i % 10) / 10.0; }

static int pread_full(int fd, void *buf, size_t len, off_t off)
{
    char *p = buf;
    while (len > 0) {
        ssize_t r = pread(fd, p, len, off);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return 1;
        }
        p += r;
        len -= (size_t)r;
        off += r;
    }
    return 0;
}

int load_row(const opts_t *o, int fd, uint64_t smix, long i, double *row)
{
    long n = o->n;
    if (o->gen) {
        double s = 0.0;
        for (long j = 0; j < n; j++) {
            row[j] = gen_elem(smix, i, j);
            s += row[j] * xtrue_elem(j);
        }
        row[n] = s;
        return 0;
    }
    off_t base = (off_t)sizeof(int64_t);
    if (pread_full(fd, row, (size_t)n * sizeof(double), base + (off_t)i * n * (off_t)sizeof(double)))
        return 1;
    if (pread_full(fd, row + n, sizeof(double), base + ((off_t)n * n + i) * (off_t)sizeof(double)))
        return 1;
    return 0;
}

void tri_solve(const double *T, int m, double *x)
{
    for (int i = m - 1; i >= 0; i--) {
        const double *t = T + (size_t)i * (m + 1);
        double s = 0.0;
        for (int j = i + 1; j < m; j++) s += t[j] * x[j];
        x[i] = (t[m] - s) / t[i];
    }
}

void resid_init(resid_acc_t *acc) { acc->r = acc->a = acc->b = 0.0; }

int resid_row(const opts_t *o, int fd, uint64_t smix, long i, const double *x,
              double *scratch, resid_acc_t *acc)
{
    long n = o->n;
    if (load_row(o, fd, smix, i, scratch)) return 1;
    double s = 0.0, sa = 0.0;
    for (long j = 0; j < n; j++) {
        s += scratch[j] * x[j];
        sa += fabs(scratch[j]);
    }
    double r = fabs(s - scratch[n]);
    if (r > acc->r || isnan(r)) acc->r = r;
    if (sa > acc->a) acc->a = sa;
    if (fabs(scratch[n]) > acc->b) acc->b = fabs(scratch[n]);
    return 0;
}

void resid_merge(resid_acc_t *dst, const resid_acc_t *src)
{
    if (src->r > dst->r || isnan(src->r)) dst->r = src->r;
    if (src->a > dst->a) dst->a = src->a;
    if (src->b > dst->b) dst->b = src->b;
}

void resid_finish(long n, const resid_acc_t *acc, const double *x, double *resid, double *hpl)
{
    double xn = 0.0;
    for (long i = 0; i < n; i++)
        if (fabs(x[i]) > xn || isnan(x[i])) xn = fabs(x[i]);
    double denom = acc->a * xn + acc->b;
    *resid = denom > 0 ? acc->r / denom : acc->r;
    *hpl = *resid / ((double)n * DBL_EPSILON);
}

double err_vs_true(const opts_t *o, const double *x)
{
    if (!o->gen) return NAN;
    double e = 0.0, t = 0.0;
    for (long i = 0; i < o->n; i++) {
        double d = fabs(x[i] - xtrue_elem(i));
        if (d > e || isnan(d)) e = d;
        if (fabs(xtrue_elem(i)) > t) t = fabs(xtrue_elem(i));
    }
    return e / t;
}

int write_vector(const char *path, long n, const double *x)
{
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Не записать %s: %s\n", path, strerror(errno));
        return 1;
    }
    int64_t n64 = n;
    int bad = fwrite(&n64, sizeof n64, 1, f) != 1 || fwrite(x, sizeof(double), (size_t)n, f) != (size_t)n;
    bad |= fclose(f) != 0;
    if (bad) fprintf(stderr, "Ошибка записи %s\n", path);
    return bad;
}

double wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void print_result(const char *impl, long n, int p, double t, double resid,
                  double hpl, double err, const char *status)
{
    double nd = (double)n;
    double flops = 2.0 / 3.0 * nd * nd * nd + 2.0 * nd * nd;
    printf("RESULT impl=%s n=%ld p=%d time=%.6f gflops=%.3f resid=%.3e hpl=%.3e err=%.3e status=%s\n",
           impl, n, p, t, t > 0 ? flops / t * 1e-9 : 0.0, resid, hpl, err, status);
    fflush(stdout);
}
