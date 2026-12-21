#!/usr/bin/env python3
"""Таблицы и графики по результатам замеров (только стандартная библиотека).

  python3 bench/make_report.py [results/*.csv ...]

Читает CSV из bench/threads.sbatch и bench/mpi.sbatch (по умолчанию все
results/*.csv), берёт медиану времени по повторам и считает
  ускорение S(p) = T(1) / T(p)  (относительно той же реализации на 1 исполнителе),
  эффективность E(p) = S(p) / p.
Пишет графики report/img/*.svg и полные таблицы results/summary.md.
"""
import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
IMPLS = ["pthreads", "omp", "mpi", "py"]
NAMES = {"pthreads": "C + pthreads", "omp": "C + OpenMP", "mpi": "C + MPI", "py": "Python + MPI"}
COLORS = {"pthreads": "#257de0", "omp": "#f47230", "mpi": "#00b894", "py": "#f2a600"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(paths):
    times = defaultdict(list)  # (impl, n, p) -> [time]
    bad = []
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["status"] != "ok":
                    bad.append((path, r))
                    continue
                times[(r["impl"], int(r["n"]), int(r["p"]))].append(float(r["time"]))
    return times, bad


def summarize(times):
    """(impl, n) -> {p: (T_med, S, E, число повторов)}"""
    out = defaultdict(dict)
    for (impl, n, p), ts in times.items():
        out[(impl, n)][p] = statistics.median(ts), len(ts)
    res = {}
    for key, d in out.items():
        if 1 not in d:
            continue
        t1 = d[1][0]
        res[key] = {p: (t, t1 / t, t1 / t / p, k) for p, (t, k) in sorted(d.items())}
    return res


# ------------------------------------------------------------------ SVG
def nice_ticks(lo, hi, count=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / count))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= count:
            step *= m
            break
    t = math.floor(lo / step) * step
    ticks = []
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            ticks.append(round(t, 10))
        t += step
    return ticks


def fmt(v):
    return f"{v:g}" if v < 1000 else f"{v:.0f}"


def line_chart(path, title, subtitle, series, ylabel, ideal=None, ymax=None, logy=False):
    """series: [(impl, [(p, y), ...])]; ось p линейная."""
    W, H = 720, 400
    L, R, T, B = 64, 128, 64, 52
    pw, ph = W - L - R, H - T - B
    xs = [p for _, pts in series for p, _ in pts]
    ys = [y for _, pts in series for _, y in pts]
    if not xs:
        return False
    xmax = max(xs)
    x0, x1 = 0.0, float(max(xmax, 2))
    if logy:
        y0 = 10 ** math.floor(math.log10(min(ys)))
        y1 = 10 ** math.ceil(math.log10(max(ys)))
        ty = lambda v: T + ph - (math.log10(v) - math.log10(y0)) / (math.log10(y1) - math.log10(y0)) * ph  # noqa: E731
        yticks = [10 ** e for e in range(int(math.log10(y0)), int(math.log10(y1)) + 1)]
    else:
        y0 = 0.0
        # линия идеала обрезается по данным, иначе до p = 112 она сплющивает реальные кривые
        y1 = max([ymax or 0.0, max(ys) * (1.3 if ideal else 1.08)])
        ty = lambda v: T + ph - (v - y0) / (y1 - y0) * ph  # noqa: E731
        yticks = nice_ticks(0, y1)
    tx = lambda p: L + (p - x0) / (x1 - x0) * pw  # noqa: E731

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="26" font-size="16" font-weight="600" fill="{INK}">{title}</text>',
         f'<text x="{L}" y="46" font-size="12" fill="{INK2}">{subtitle}</text>']
    for v in yticks:
        y = ty(v)
        s.append(f'<line x1="{L}" x2="{L + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{L - 8}" y="{y + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{fmt(v)}</text>')
    pticks = sorted({p for p in xs})
    for p in [t for t in nice_ticks(0, xmax, 8) if t > 0] or pticks:
        p = int(p) if float(p).is_integer() else p
        x = tx(p)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T + ph}" y2="{T + ph + 4}" stroke="{AXIS}"/>')
        s.append(f'<text x="{x:.1f}" y="{T + ph + 18}" font-size="11" fill="{INK2}" text-anchor="middle">{p}</text>')
    s.append(f'<line x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}" stroke="{AXIS}" stroke-width="1"/>')
    s.append(f'<text x="{L + pw / 2}" y="{H - 10}" font-size="12" fill="{INK2}" text-anchor="middle">'
             f'число потоков / процессов p</text>')
    s.append(f'<text x="16" y="{T + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" '
             f'transform="rotate(-90 16 {T + ph / 2})">{ylabel}</text>')
    if ideal:
        p_end = xmax  # идеал S = p: доводим до верхнего края графика
        while p_end > 1 and ideal(p_end) > y1:
            p_end -= 1
        pts = [(p, ideal(p)) for p in (1, p_end)]
        d = " ".join(f"{tx(p):.1f},{ty(min(v, y1)):.1f}" for p, v in pts)
        s.append(f'<polyline points="{d}" fill="none" stroke="{AXIS}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        p_last = pts[-1][0]
        s.append(f'<text x="{tx(p_last) + 6:.1f}" y="{ty(min(ideal(p_last), y1)) + 12:.1f}" font-size="11" '
                 f'fill="{INK2}">идеал</text>')
    labels = []
    for impl, pts in series:
        c = COLORS[impl]
        d = " ".join(f"{tx(p):.1f},{ty(v):.1f}" for p, v in pts)
        s.append(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round"/>')
        for p, v in pts:
            s.append(f'<circle cx="{tx(p):.1f}" cy="{ty(v):.1f}" r="4" fill="{c}" stroke="#ffffff" stroke-width="2">'
                     f'<title>{NAMES[impl]}, p={p}: {v:.3g}</title></circle>')
        p, v = pts[-1]
        labels.append([ty(v), impl, tx(p)])
    labels.sort()  # подписи на концах линий, раздвинутые по вертикали
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 15)
    for y, impl, x in labels:
        s.append(f'<circle cx="{L + pw + 14}" cy="{y:.1f}" r="4" fill="{COLORS[impl]}"/>')
        s.append(f'<text x="{L + pw + 22}" y="{y + 4:.1f}" font-size="12" fill="{INK}">{NAMES[impl]}</text>')
    s.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(s) + "\n")
    return True


# --------------------------------------------------------------- markdown
def group_table(res, impls, n):
    ps = sorted({p for impl in impls for p in res.get((impl, n), {})})
    present = [i for i in impls if (i, n) in res]
    if not present:
        return []
    head = "| p | " + " | ".join(f"{NAMES[i]}: T, с | S | E" for i in present) + " |"
    lines = [head, "|---:|" + "---:|---:|---:|" * len(present)]
    for p in ps:
        cells = []
        for i in present:
            v = res[(i, n)].get(p)
            cells.append(f"{v[0]:.3f} | {v[1]:.2f} | {v[2]:.2f}" if v else "- | - | -")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return lines


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "results", "*.csv")))
    if not paths:
        print("Нет CSV в results/")
        return 1
    times, bad = load(paths)
    res = summarize(times)
    img = os.path.join(ROOT, "report", "img")
    os.makedirs(img, exist_ok=True)
    ns = sorted({n for _, n in res})
    groups = [("Общая память (один узел)", ["pthreads", "omp"]), ("Распределённая память (MPI)", ["mpi", "py"])]

    md = [f"Источник: {', '.join(os.path.relpath(p, ROOT) for p in paths)}. "
          "T - медиана времени по повторам (прямой и обратный ход, без генерации матрицы), "
          "S = T(1)/T(p), E = S/p.\n"]
    for n in ns:
        md.append(f"### n = {n}\n")
        for kind, impls, ylabel, kw in [
            ("speedup", IMPLS, "ускорение S(p)", dict(ideal=lambda p: p)),
            ("efficiency", IMPLS, "эффективность E(p)", dict(ymax=1.1)),
            ("time", IMPLS, "время, с (лог. шкала)", dict(logy=True)),
        ]:
            idx = {"speedup": 1, "efficiency": 2, "time": 0}[kind]
            series = [(i, [(p, v[idx]) for p, v in res[(i, n)].items()]) for i in impls if (i, n) in res]
            title = {"speedup": "Ускорение", "efficiency": "Эффективность", "time": "Время решения"}[kind]
            fn = f"{kind}_n{n}.svg"
            if line_chart(os.path.join(img, fn), f"{title}, n = {n}",
                          "все 4 реализации; 1 исполнитель = своя же реализация на p = 1", series, ylabel, **kw):
                md.append(f"![{title}, n = {n}](../report/img/{fn})\n")
        for gname, impls in groups:
            t = group_table(res, impls, n)
            if t:
                md.append(f"**{gname}**\n")
                md.extend(t)
                md.append("")
    if bad:
        md.append(f"\nЗапусков со статусом не ok: {len(bad)} (не учитывались).")
    block = "\n".join(md)

    out = os.path.join(ROOT, "results", "summary.md")
    with open(out, "w") as f:
        f.write("# Результаты замеров\n\n" + block + "\n")
    print(f"{os.path.relpath(out, ROOT)} и графики report/img/*.svg обновлены ({len(ns)} размеров, {len(paths)} файлов)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
