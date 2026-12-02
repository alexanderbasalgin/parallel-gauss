#!/usr/bin/env python3
"""Метод Гаусса с выбором главного элемента по столбцу: Python + MPI (mpi4py + NumPy).

Схема та же, что в src/gauss_mpi.c:
  * строка r хранится у процесса r mod P (циклическое распределение строк);
  * шаг k: локальный максимум |a_rk| -> сбор кандидатов всех процессов
    (Allgather, по 2 числа) -> одинаковый выбор главной строки p у всех ->
    владелец рассылает хвост строки a_p[k..n] (Bcast) -> обновление своих строк
    одной векторной операцией NumPy;
  * обратный ход блочный: диагональный блок собирается Allreduce(SUM),
    решается каждым процессом, правые части своих строк обновляются
    умножением матрицы на вектор.

Запуск:
  mpirun -np 4 python3 python/gauss_mpi.py --gen 2000
  mpirun -np 4 python3 python/gauss_mpi.py --input tests/data/t10_random_100.bin --output x.bin
"""
import argparse
import sys

import numpy as np

EPS = np.finfo(np.float64).eps
U64 = np.uint64
CHUNK = 1 << 18   # элементов во временном массиве при обновлении строк


# ---------------------------------------------------------------- генератор
def splitmix64(z):
    """splitmix64 над массивом uint64 (переполнение - по модулю 2^64, как в C)."""
    z = np.asarray(z, dtype=U64)
    with np.errstate(over="ignore"):
        z = z + U64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> U64(30))) * U64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> U64(27))) * U64(0x94D049BB133111EB)
    return z ^ (z >> U64(31))


def seed_mix(seed):
    return splitmix64(np.array([seed], dtype=U64))[0]


def gen_row(smix, i, n):
    """Строка i матрицы режима --gen, побитово как gen_elem() в src/common.c."""
    j = np.arange(n, dtype=U64)
    key = (U64(i) << U64(32)) | j
    h = splitmix64(key ^ smix)
    return (h >> U64(11)).astype(np.float64) * 2.0**-53 * 2.0 - 1.0


def xtrue(n):
    return 1.0 + (np.arange(n) % 10) / 10.0


# ------------------------------------------------------------- ввод-вывод
def read_n(path):
    return int(np.fromfile(path, dtype="<i8", count=1)[0])


def load_rows(args, n, rows):
    """Исходные строки rows расширенной матрицы: массив len(rows) x (n+1)."""
    out = np.empty((len(rows), n + 1))
    if args.gen is not None:
        smix = seed_mix(args.seed)
        xt = xtrue(n)
        for q, r in enumerate(rows):
            out[q, :n] = gen_row(smix, int(r), n)
            out[q, n] = out[q, :n] @ xt
    else:
        mm = np.memmap(args.input, dtype="<f8", mode="r", offset=8, shape=(n * n + n,))
        A = mm[: n * n].reshape(n, n)
        out[:, :n] = A[rows]
        out[:, n] = mm[n * n + np.asarray(rows, dtype=np.int64)]
        del mm
    return out


def write_vector(path, x):
    with open(path, "wb") as f:
        np.array([len(x)], dtype="<i8").tofile(f)
        np.asarray(x, dtype="<f8").tofile(f)


# ----------------------------------------------------------------- решение
def tri_solve(T, m):
    """Верхнетреугольная система m x m, T: m x (m+1), последний столбец - правая часть."""
    x = np.empty(m)
    for i in range(m - 1, -1, -1):
        s = T[i, i + 1 : m] @ x[i + 1 : m] if i + 1 < m else 0.0
        x[i] = (T[i, m] - s) / T[i, i]
    return x


def solve(comm, MPI, A, gidx, n, tol, B):
    """A - свои строки (nloc x (n+1)), gidx - их глобальные номера.
    Возвращает (x, None) или (None, шаг, на котором матрица вырождена)."""
    P, me = comm.Get_size(), comm.Get_rank()
    nloc = A.shape[0]
    lstep = np.empty(nloc, dtype=np.int64)   # шаг, на котором строка стала ведущей
    buf = np.empty(n + 1)
    cand = np.empty(2)
    allc = np.empty(2 * P)
    s = 0                                    # A[:s] - использованные строки

    # ---------------- прямой ход
    for k in range(n):
        q = -1
        if s < nloc:
            col = np.abs(A[s:, k])
            v = col.max()
            ties = np.flatnonzero(col == v)
            q = s + (ties[np.argmin(gidx[s + ties])] if len(ties) > 1 else ties[0])
            cand[0], cand[1] = v, gidx[q]
        else:
            cand[0], cand[1] = -1.0, float(n)
        comm.Allgather(cand, allc)
        vals, rows = allc[0::2], allc[1::2]
        V = vals.max()
        if not V > tol:
            return None, k
        p = int(rows[vals == V].min())
        owner = p % P
        prow = buf[: n - k + 1]
        if me == owner:
            if q != s:                       # своя главная строка - в начало активных
                A[[s, q]] = A[[q, s]]
                gidx[[s, q]] = gidx[[q, s]]
            lstep[s] = k
            prow[:] = A[s, k:]
            s += 1
        comm.Bcast(prow, root=owner)
        if s < nloc:
            l = A[s:, k] / prow[0]
            pr = prow[1:]
            # обновление кусками по ~2 МБ: временный массив np.outer остаётся
            # в кэше и не выделяется заново огромным блоком на каждом шаге
            step = max(1, CHUNK // len(pr)) if len(pr) else nloc
            for a in range(s, nloc, step):
                b = min(a + step, nloc)
                A[a:b, k + 1 :] -= np.outer(l[a - s : b - s], pr)

    # ---------------- обратный ход
    x = np.empty(n)
    lim = nloc
    for k1 in range(n, 0, -B):
        k0 = max(0, k1 - B)
        m = k1 - k0
        hi = lim
        lim = int(np.searchsorted(lstep[:hi], k0))   # lstep возрастает
        T = np.zeros((m, m + 1))
        idx = lstep[lim:hi] - k0
        T[idx, :m] = A[lim:hi, k0:k1]
        T[idx, m] = A[lim:hi, n]
        comm.Allreduce(MPI.IN_PLACE, T, op=MPI.SUM)
        xb = tri_solve(T, m)
        x[k0:k1] = xb
        if lim > 0:
            A[:lim, n] -= A[:lim, k0:k1] @ xb
    return x, None


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Метод Гаусса, Python + MPI")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gen", type=int, metavar="N", help="сгенерировать систему N x N")
    src.add_argument("--input", metavar="FILE", help="прочитать систему из файла")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--output", metavar="FILE")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--no-check", dest="check", action="store_false")
    args = ap.parse_args(argv)
    if args.gen is not None and args.gen <= 0 or args.block < 1:
        ap.error("N и B должны быть положительными")
    return args


def main(argv=None, MPI=None):
    if MPI is None:
        from mpi4py import MPI
    comm = MPI.COMM_WORLD
    P, me = comm.Get_size(), comm.Get_rank()
    try:
        args = parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    n = args.gen if args.gen is not None else read_n(args.input)

    myrows = np.arange(me, n, P, dtype=np.int64)
    A = load_rows(args, n, myrows)
    gidx = myrows.copy()
    amax = np.array([np.abs(A[:, :n]).max() if len(myrows) else 0.0])
    comm.Allreduce(MPI.IN_PLACE, amax, op=MPI.MAX)
    tol = n * EPS * amax[0]

    comm.Barrier()
    t0 = MPI.Wtime()
    x, sing_step = solve(comm, MPI, A, gidx, n, tol, args.block)
    t = np.array([MPI.Wtime() - t0])
    comm.Allreduce(MPI.IN_PLACE, t, op=MPI.MAX)
    t = t[0]

    nd = float(n)
    flops = 2.0 / 3.0 * nd**3 + 2.0 * nd**2
    if x is None:
        if me == 0:
            print(f"Матрица вырождена (нет ненулевого главного элемента на шаге {sing_step})")
            print(f"RESULT impl=py n={n} p={P} time=0.000000 gflops=0.000 resid=nan hpl=nan "
                  f"err=nan status=singular", flush=True)
        return 2

    resid = hpl = float("nan")
    if args.check:   # невязка по исходным строкам (вне замера времени)
        orig = load_rows(args, n, myrows)
        r = orig[:, :n] @ x - orig[:, n] if len(myrows) else np.zeros(0)
        acc = np.array([np.abs(r).max() if len(r) else 0.0,
                        np.abs(orig[:, :n]).sum(axis=1).max() if len(r) else 0.0,
                        np.abs(orig[:, n]).max() if len(r) else 0.0])
        comm.Allreduce(MPI.IN_PLACE, acc, op=MPI.MAX)
        denom = acc[1] * np.abs(x).max() + acc[2]
        resid = acc[0] / denom if denom > 0 else acc[0]
        hpl = resid / (n * EPS)
    err = float("nan")
    if args.gen is not None:
        xt = xtrue(n)
        err = np.abs(x - xt).max() / np.abs(xt).max()

    rc = 0
    if me == 0:
        print(f"RESULT impl=py n={n} p={P} time={t:.6f} gflops={flops / t * 1e-9 if t > 0 else 0:.3f} "
              f"resid={resid:.3e} hpl={hpl:.3e} err={err:.3e} status=ok", flush=True)
        if args.output:
            write_vector(args.output, x)
    return rc


if __name__ == "__main__":
    sys.exit(main())
