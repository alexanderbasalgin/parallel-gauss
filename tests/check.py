#!/usr/bin/env python3
"""Проверка решений, полученных реализациями, по эталону и по невязке.

Использование: python3 tests/check.py ДАННЫЕ РЕЗУЛЬТАТЫ
  ДАННЫЕ     - папка из make_tests.py (manifest.txt, *.bin, *.ref.bin)
  РЕЗУЛЬТАТЫ - папка из run_tests.sh: codes.txt и файлы решений
               codes.txt: impl p test mode exitcode  (mode = file | gen)
               решение:   <impl>_p<p>_<test>_<mode>.x.bin

Тест пройден, если
  * expect=ok:       код 0, ||x - x_ref||inf/||x_ref||inf <= tol_x и
                     ||Ax-b||inf / (eps n (||A|| ||x|| + ||b||)) < 16 (критерий HPL);
  * expect=singular: код 2 (программа сообщила о вырожденной матрице).
Дополнительно для каждого теста считается максимальное расхождение решений
между всеми реализациями и числами потоков/процессов.
Итог: таблица в консоль и в РЕЗУЛЬТАТЫ/summary.md, код возврата 1 при ошибках.
"""
import os
import sys
from collections import defaultdict

import numpy as np

EPS = np.finfo(np.float64).eps
IMPL_ORDER = ["pthreads", "omp", "mpi", "py"]


def read_system(path):
    n = int(np.fromfile(path, dtype="<i8", count=1)[0])
    data = np.fromfile(path, dtype="<f8", offset=8)
    return data[: n * n].reshape(n, n), data[n * n : n * n + n]


def read_vector(path):
    n = int(np.fromfile(path, dtype="<i8", count=1)[0])
    x = np.fromfile(path, dtype="<f8", offset=8)
    if len(x) != n:
        raise ValueError(f"{path}: ожидалось {n} чисел, прочитано {len(x)}")
    return x


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    data, res = sys.argv[1], sys.argv[2]
    manifest = {}
    for line in open(os.path.join(data, "manifest.txt")):
        if line.startswith("#") or not line.strip():
            continue
        name, n, expect, tol, gen = line.split()
        manifest[name] = dict(n=int(n), expect=expect, tol=float(tol), gen=gen)

    cache = {}
    rows = []          # (impl, p, test, mode, ok, err, hpl, note)
    sols = defaultdict(list)
    for line in open(os.path.join(res, "codes.txt")):
        if not line.strip():
            continue
        impl, p, test, mode, code = line.split()
        p, code = int(p), int(code)
        m = manifest[test]
        if m["expect"] == "singular":
            ok = code == 2
            rows.append((impl, p, test, mode, ok, np.nan, np.nan, "" if ok else f"код {code}, ожидался 2"))
            continue
        xpath = os.path.join(res, f"{impl}_p{p}_{test}_{mode}.x.bin")
        if code != 0 or not os.path.exists(xpath):
            rows.append((impl, p, test, mode, False, np.nan, np.nan, f"код {code}"))
            continue
        if test not in cache:
            A, b = read_system(os.path.join(data, test + ".bin"))
            xr = read_vector(os.path.join(data, test + ".ref.bin"))
            cache[test] = (A, b, xr)
        A, b, xr = cache[test]
        x = read_vector(xpath)
        err = np.abs(x - xr).max() / np.abs(xr).max()
        r = np.abs(A @ x - b).max()
        denom = np.abs(A).sum(axis=1).max() * np.abs(x).max() + np.abs(b).max()
        hpl = r / denom / (len(x) * EPS)
        ok = bool(err <= m["tol"] and hpl < 16)
        note = "" if ok else f"err {err:.1e} > {m['tol']:.1e}" if err > m["tol"] else f"hpl {hpl:.1f}"
        rows.append((impl, p, test, mode, ok, err, hpl, note))
        sols[test].append(((impl, p, mode), x))

    # расхождение между реализациями и числами потоков
    spread = {}
    for test, lst in sols.items():
        base = lst[0][1]
        spread[test] = max(np.abs(x - base).max() / max(np.abs(base).max(), 1e-300) for _, x in lst)
    # совпадают ли побитово все C-реализации
    bitwise = {}
    for test, lst in sols.items():
        cx = [x for (impl, _, _), x in lst if impl != "py"]
        bitwise[test] = all(np.array_equal(cx[0], x) for x in cx) if cx else None

    impls = sorted({r[0] for r in rows}, key=lambda s: IMPL_ORDER.index(s) if s in IMPL_ORDER else 99)
    ps = sorted({r[1] for r in rows})
    out = []
    out.append("## Итог по реализациям (пройдено / всего)\n")
    out.append("| Реализация | " + " | ".join(f"P={p}" for p in ps) + " |")
    out.append("|---|" + "---|" * len(ps))
    for impl in impls:
        cells = []
        for p in ps:
            rr = [r for r in rows if r[0] == impl and r[1] == p]
            cells.append(f"{sum(r[4] for r in rr)}/{len(rr)}" if rr else "-")
        out.append(f"| {impl} | " + " | ".join(cells) + " |")

    out.append("\n## По тестам\n")
    out.append("| Тест | n | Ожидается | Допуск x | Макс. ошибка x | Макс. HPL | Разброс решений | C побитово | Пройдено |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for test, m in manifest.items():
        rr = [r for r in rows if r[2] == test]
        if not rr:
            continue
        errs = [r[5] for r in rr if not np.isnan(r[5])]
        hpls = [r[6] for r in rr if not np.isnan(r[6])]
        bw = bitwise.get(test)
        out.append(
            f"| {test} | {m['n']} | {m['expect']} | {m['tol']:.0e} | "
            f"{max(errs):.1e} | {max(hpls):.2f} | {spread.get(test, 0):.1e} | "
            f"{'да' if bw else '-' if bw is None else 'нет'} | {sum(r[4] for r in rr)}/{len(rr)} |"
            if errs else
            f"| {test} | {m['n']} | {m['expect']} | - | - | - | - | - | {sum(r[4] for r in rr)}/{len(rr)} |"
        )

    fails = [r for r in rows if not r[4]]
    if fails:
        out.append("\n## Ошибки\n")
        for impl, p, test, mode, _, _, _, note in fails:
            out.append(f"- {impl} P={p} {test} ({mode}): {note}")
    out.append(f"\nВсего запусков: {len(rows)}, пройдено: {len(rows) - len(fails)}, ошибок: {len(fails)}")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(res, "summary.md"), "w") as f:
        f.write(text + "\n")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
