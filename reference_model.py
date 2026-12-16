#!/usr/bin/env python3
"""
последовательная ЭТАЛОННАЯ модель (аналог «модельки на Matlab»).

Классический CEM без какого-либо распараллеливания и с точным глобальным отбором элиты:
из всех N точек берутся K = P*k_loc лучших (P = --workers, чтобы размер элиты совпадал
с параллельными версиями). Параллельные версии берут по k_loc лучших от каждого воркера
(«стратифицированная» элита); при i.i.d. выборках это статистически эквивалентно.
Поддерживается только T=1 (синхронизация на каждой итерации).

Запуск: python3 reference_model.py --workers 4 --pop 2000 --noise 0.1 --seed 7
"""
import argparse

import numpy as np

from cem_model import func_bounds, noisy_value, k_loc_of, print_result


def main():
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
    ap.add_argument("--workers", type=int, default=1)
    a, _ = ap.parse_known_args()

    d, P = a.dim, a.workers
    K = k_loc_of(a.elite, a.pop // P) * P
    lo, hi = func_bounds(a.func)
    rng = np.random.default_rng([a.seed, 999])
    mu = np.full(d, 0.5 * (lo + hi))
    sigma = np.full(d, 0.5 * (hi - lo))

    import time
    t0 = time.perf_counter()
    for _ in range(a.iters):
        X = np.clip(mu + sigma * rng.standard_normal((a.pop, d)), lo, hi)
        y = noisy_value(a.func, X, a.meas, a.noise, rng)
        E = X[np.argsort(y)[:K]]
        mu = E.mean(axis=0)
        sigma = np.maximum(E.std(axis=0), a.sigma_min)
    print_result("reference", P, a, mu, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
