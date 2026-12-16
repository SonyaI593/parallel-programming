"""
общие функции для Python-версий (целевые функции, замеры, печать результата).
"""
import math

import numpy as np


def shift(d):
    return 1.0 + 0.25 * (np.arange(d) % 8)


def func_bounds(func):
    return {0: (-5.0, 5.0), 1: (-5.12, 5.12), 2: (-2.048, 2.048)}[func]


def func_optimum(func, d):
    return np.ones(d) if func == 2 else shift(d)


def objective(func, X):
    """Значения БЕЗ шума для массива точек X формы (n, d) или одной точки (d,)."""
    X = np.atleast_2d(X)
    d = X.shape[1]
    if func == 0:
        return ((X - shift(d)) ** 2).sum(axis=1)
    if func == 1:
        Z = X - shift(d)
        return (Z * Z - 10.0 * np.cos(2.0 * math.pi * Z) + 10.0).sum(axis=1)
    a = X[:, 1:] - X[:, :-1] ** 2
    b = 1.0 - X[:, :-1]
    return (100.0 * a * a + b * b).sum(axis=1)


def noisy_value(func, X, meas, noise, rng):
    """Среднее M шумных замеров f(x) + noise*N(0,1) для каждой строки X."""
    acc = np.zeros(X.shape[0])
    for _ in range(meas):
        acc += objective(func, X) + noise * rng.standard_normal(X.shape[0])
    return acc / meas


def k_loc_of(elite, n_loc):
    k = int(math.floor(elite * n_loc + 0.5))
    return max(2, min(k, n_loc))


def print_result(impl, workers, a, mu, seconds):
    mu = np.asarray(mu)
    opt = func_optimum(a.func, a.dim)
    dist = float(np.linalg.norm(mu - opt))
    f = float(objective(a.func, mu)[0])
    print(f"RESULT impl={impl} workers={workers} func={a.func} dim={a.dim} pop={a.pop} "
          f"meas={a.meas} iters={a.iters} sync={a.sync} noise={a.noise:g} seed={a.seed} "
          f"f={f:.12e} dist={dist:.12e} time={seconds:.6f}", flush=True)
