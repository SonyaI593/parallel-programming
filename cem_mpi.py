#!/usr/bin/env python3
"""
метод кросс-энтропии, Python + MPI (mpi4py + numpy).

Тот же алгоритм, что в C-версиях: каждый процесс сэмплирует N/P точек, делает M шумных
замеров, оставляет k_loc лучших; каждые T итераций один Allreduce(SUM) над 2*d суммами.

Запуск:  mpirun -np 4 python3 cem_mpi.py --pop 2000 --iters 60
Зависимости: pip install mpi4py numpy
"""
import argparse
import sys

import numpy as np
from mpi4py import MPI

from cem_model import (func_bounds, func_optimum, objective, noisy_value,
                       k_loc_of, print_result)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=5)
    ap.add_argument("--pop", type=int, default=2000)
    ap.add_argument("--elite", type=float, default=0.1)
    ap.add_argument("--meas", type=int, default=4)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--sync", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--func", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--sigma_min", type=float, default=1e-6)
    args, _ = ap.parse_known_args()   # --threads (общий интерфейс) игнорируется

    if args.pop % size != 0:
        if rank == 0:
            print(f"error: --pop ({args.pop}) must be divisible by number of processes ({size})",
                  file=sys.stderr)
        sys.exit(1)

    d = args.dim
    n_loc = args.pop // size
    k_loc = k_loc_of(args.elite, n_loc)
    lo, hi = func_bounds(args.func)
    rng = np.random.default_rng([args.seed, rank])      # независимый поток на процесс

    mu = np.full(d, 0.5 * (lo + hi))
    sigma = np.full(d, 0.5 * (hi - lo))

    comm.Barrier()
    t0 = MPI.Wtime()

    for it in range(args.iters):
        # 1) выборка и шумные замеры (Монте-Карло усреднение по M замерам)
        X = np.clip(mu + sigma * rng.standard_normal((n_loc, d)), lo, hi)
        y = noisy_value(args.func, X, args.meas, args.noise, rng)
        # 2) локальная элита и суммы
        idx = np.argpartition(y, k_loc - 1)[:k_loc]
        E = X[idx]
        buf = np.concatenate([E.sum(axis=0), (E * E).sum(axis=0)])

        do_sync = ((it + 1) % args.sync == 0) or it == args.iters - 1
        if do_sync:
            comm.Allreduce(MPI.IN_PLACE, buf, op=MPI.SUM)       # <- единственный обмен
            cnt = k_loc * size
        else:
            cnt = k_loc
        m = buf[:d] / cnt
        var = np.maximum(buf[d:] / cnt - m * m, 0.0)
        mu = m
        sigma = np.maximum(np.sqrt(var), args.sigma_min)

    dt = MPI.Wtime() - t0
    dt_max = comm.reduce(dt, op=MPI.MAX, root=0)
    if rank == 0:
        print_result("mpi_py", size, args, mu, dt_max)


if __name__ == "__main__":
    main()
