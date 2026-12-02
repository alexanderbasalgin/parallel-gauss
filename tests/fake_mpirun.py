#!/usr/bin/env python3
"""Имитация mpirun для python/gauss_mpi.py без MPI: P «процессов» - потоки
в одном интерпретаторе, коллективные операции - через общий барьер.

Нужен только для проверки логики алгоритма там, где нет MPI и mpi4py.
Время работы при этом смысла не имеет.

  python3 tests/fake_mpirun.py -np 4 [python3] python/gauss_mpi.py --gen 300
"""
import importlib.util
import sys
import threading
import time
import types

import numpy as np

IN_PLACE = object()
OPS = {
    "sum": lambda vals: np.sum(vals, axis=0),
    "max": lambda vals: np.max(vals, axis=0),
    "min": lambda vals: np.min(vals, axis=0),
}


class World:
    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size)
        self.slots = [None] * size


class Comm:
    def __init__(self, world, rank):
        self.w, self.rank = world, rank

    def Get_size(self):
        return self.w.size

    def Get_rank(self):
        return self.rank

    def _exchange(self, obj):
        self.w.slots[self.rank] = obj
        self.w.barrier.wait()
        vals = list(self.w.slots)
        self.w.barrier.wait()
        return vals

    def Barrier(self):
        self.w.barrier.wait()

    def Bcast(self, buf, root=0):
        vals = self._exchange(np.array(buf, copy=True) if self.rank == root else None)
        if vals[root].shape != buf.shape:
            raise RuntimeError("Bcast: разные размеры буферов")
        buf[...] = vals[root]

    def Allgather(self, sendbuf, recvbuf):
        vals = self._exchange(np.array(sendbuf, copy=True))
        recvbuf[...] = np.concatenate(vals)

    def Allreduce(self, sendbuf, recvbuf, op="sum"):
        src = recvbuf if sendbuf is IN_PLACE else sendbuf
        vals = self._exchange(np.array(src, copy=True))
        if len({v.shape for v in vals}) != 1:
            raise RuntimeError("Allreduce: разные размеры буферов")
        recvbuf[...] = OPS[op](np.stack(vals))


def main():
    args = sys.argv[1:]
    if len(args) < 3 or args[0] != "-np":
        print(__doc__)
        return 2
    size = int(args[1])
    rest = args[2:]
    while rest and not rest[0].endswith(".py"):   # пропустить «python3»
        rest = rest[1:]
    script, prog_args = rest[0], rest[1:]
    spec = importlib.util.spec_from_file_location("prog", script)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, script.rsplit("/", 1)[0] if "/" in script else ".")
    spec.loader.exec_module(mod)

    world = World(size)
    codes = [None] * size

    def run(rank):
        ns = types.SimpleNamespace(COMM_WORLD=Comm(world, rank), IN_PLACE=IN_PLACE,
                                   SUM="sum", MAX="max", MIN="min", Wtime=time.perf_counter)
        try:
            codes[rank] = mod.main(list(prog_args), MPI=ns)
        except threading.BrokenBarrierError:
            codes[rank] = 1
        except Exception as e:  # noqa: BLE001
            print(f"[rank {rank}] {type(e).__name__}: {e}", file=sys.stderr)
            codes[rank] = 1
            world.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return max(c or 0 for c in codes)


if __name__ == "__main__":
    sys.exit(main())
