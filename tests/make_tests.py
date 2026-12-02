#!/usr/bin/env python3
"""Набор тестовых систем и эталонных решений (NumPy / LAPACK).

Для каждого теста пишутся:
  <name>.bin      - система: int64 n, A по строкам (float64), b
  <name>.ref.bin  - эталонное решение numpy.linalg.solve (LAPACK dgesv): int64 n, x
и строка в manifest.txt:
  name n expect tol_x gen
    expect - ok | singular (ожидается сообщение о вырожденности, код 2)
    tol_x  - допустимая относительная ошибка ||x - x_ref||inf / ||x_ref||inf,
             зависит от числа обусловленности: min(1, max(1e-12, 10 n cond eps))
    gen    - для теста, совпадающего с режимом --gen программ: N:SEED, иначе '-'

Тот же набор (кроме случайных чисел) строит matlab/make_tests.m.

Запуск: python3 tests/make_tests.py [папка]   (по умолчанию tests/data)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from gauss_mpi import gen_row, seed_mix, xtrue  # noqa: E402

EPS = np.finfo(np.float64).eps


def write_system(path, A, b):
    n = A.shape[0]
    with open(path, "wb") as f:
        np.array([n], dtype="<i8").tofile(f)
        np.ascontiguousarray(A, dtype="<f8").tofile(f)
        np.asarray(b, dtype="<f8").tofile(f)


def write_vector(path, x):
    with open(path, "wb") as f:
        np.array([len(x)], dtype="<i8").tofile(f)
        np.asarray(x, dtype="<f8").tofile(f)


def build_tests():
    rng = np.random.default_rng(20261202)
    T = []  # (name, A, b, expect, gen)

    def add(name, A, x=None, b=None, expect="ok", gen="-"):
        A = np.array(A, dtype=float)
        n = A.shape[0]
        if b is None:
            if x is None:
                x = rng.uniform(-1, 1, n)
            b = A @ np.asarray(x, dtype=float)
        T.append((name, A, np.asarray(b, dtype=float), expect, gen))

    add("t01_1x1", [[4.0]], b=[2.0])
    add("t02_zero_pivot_2x2", [[0, 1], [1, 0]], b=[2, 3])                 # без перестановки - деление на 0
    add("t03_known_3x3", [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], b=[8, -11, -3])  # x = (2, 3, -1)
    add("t04_small_pivot_2x2", [[1e-20, 1], [1, 1]], b=[1, 2])             # без выбора - x1 = 0 вместо 1
    add("t05_identity_50", np.eye(50))
    add("t06_permutation_64", np.eye(64)[rng.permutation(64)])            # перестановка на каждом шаге
    add("t07_upper_tri_100", np.triu(rng.uniform(-1, 1, (100, 100))) + 4 * np.eye(100))
    add("t08_lower_tri_100", np.tril(rng.uniform(-1, 1, (100, 100))) + 4 * np.eye(100))
    M = rng.uniform(-1, 1, (200, 200))
    add("t09_diag_dominant_200", M + np.diag(np.abs(M).sum(axis=1) + 1))
    add("t10_random_100", rng.uniform(-1, 1, (100, 100)))
    add("t11_random_257", rng.uniform(-1, 1, (257, 257)))                 # n не делится на P
    add("t12_random_500", rng.uniform(-1, 1, (500, 500)))
    add("t13_random_1000", rng.uniform(-1, 1, (1000, 1000)))
    H = 1.0 / (np.arange(1, 11)[:, None] + np.arange(1, 11)[None, :] - 1)
    add("t14_hilbert_10", H, x=np.ones(10))                               # cond ~ 1.6e13
    D = rng.uniform(-1, 1, (20, 20))
    D[7] = D[3]
    add("t15_singular_dup_rows_20", D, b=rng.uniform(-1, 1, 20), expect="singular")
    Z = rng.uniform(-1, 1, (8, 8))
    Z[:, 5] = 0.0
    add("t16_singular_zero_col_8", Z, b=rng.uniform(-1, 1, 8), expect="singular")
    add("t17_scaled_1e150_200", 1e150 * rng.uniform(-1, 1, (200, 200)))   # масштабная инвариантность
    add("t18_scaled_1e-150_200", 1e-150 * rng.uniform(-1, 1, (200, 200)))
    E = rng.uniform(-1, 1, (60, 60))
    E[:, 0] = 1.0                                                         # равные кандидаты на шаге 0
    E[::2, 1] = -2.0
    add("t19_ties_60", E)
    n, seed = 300, 7                                                      # совпадает с --gen 300 --seed 7
    smix = seed_mix(seed)
    G = np.vstack([gen_row(smix, i, n) for i in range(n)])
    xt = xtrue(n)
    bg = np.array([np.dot(G[i], xt) for i in range(n)])
    add("t20_gen_300_seed7", G, b=bg, gen=f"{n}:{seed}")
    return T


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out, exist_ok=True)
    lines = ["# name n expect tol_x gen"]
    for name, A, b, expect, gen in build_tests():
        n = A.shape[0]
        write_system(os.path.join(out, name + ".bin"), A, b)
        if expect == "ok":
            x = np.linalg.solve(A, b)
            write_vector(os.path.join(out, name + ".ref.bin"), x)
            cond = np.linalg.cond(A)
            tol = min(1.0, max(1e-12, 10 * n * cond * EPS))
        else:
            tol = 0.0
        lines.append(f"{name} {n} {expect} {tol:.3e} {gen}")
        print(f"{name:28s} n={n:5d} {expect:8s} tol_x={tol:.1e}")
    with open(os.path.join(out, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Готово: {len(lines) - 1} тестов в {out}")


if __name__ == "__main__":
    main()
