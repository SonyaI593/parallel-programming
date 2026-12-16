#!/usr/bin/env python3
"""
замеры времени и ускорения для всех реализаций.

Для каждой реализации и числа воркеров P запускает алгоритм REPEATS раз (разные seed),
берёт медиану времени и считает ускорение S(P)=T(1)/T(P) и эффективность E(P)=S(P)/P.
Отдельно — зависимость времени от периода синхронизации T (при максимальном P).
Результат печатается таблицей и сохраняется в bench_results.csv.
"""
import argparse
import csv
import statistics as st

from run_tests import available, command, run


def median_time(impl, p, args, repeats):
    return st.median(run(impl, p, args + ["--seed", s])["time"] for s in range(1, repeats + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", default="1,2,4")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--impls", default="pthreads,openmp,mpi_c,mpi_py")
    ap.add_argument("--pop", type=int, default=200000)
    ap.add_argument("--dim", type=int, default=20)
    ap.add_argument("--meas", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ns = ap.parse_args()
    procs = [int(x) for x in ns.procs.split(",")]
    impls = available(ns.impls.split(","))
    base = ["--pop", ns.pop, "--dim", ns.dim, "--meas", ns.meas, "--iters", ns.iters, "--noise", 0.1]

    rows = []
    print(f"\nСильное масштабирование: pop={ns.pop}, dim={ns.dim}, meas={ns.meas}, iters={ns.iters}")
    print(f"{'impl':10s} {'P':>3s} {'time, s':>10s} {'speedup':>8s} {'effic.':>7s}")
    for impl in impls:
        t1 = None
        for p in procs:
            if command(impl, p, []) is None or ns.pop % p:
                continue
            t = median_time(impl, p, base + ["--sync", 1], ns.repeats)
            t1 = t if t1 is None else t1
            print(f"{impl:10s} {p:3d} {t:10.4f} {t1 / t:8.2f} {t1 / t / p:7.2f}")
            rows.append(dict(kind="scaling", impl=impl, P=p, T=1, time=t, speedup=t1 / t, efficiency=t1 / t / p))

    print("\nВлияние периода синхронизации T (максимальное P, мало вычислений на итерацию —"
          " накладные расходы на коммуникации видны лучше)")
    light = ["--pop", 4000, "--dim", ns.dim, "--meas", 1, "--iters", 300, "--noise", 0.1]
    print(f"{'impl':10s} {'P':>3s} {'T':>4s} {'time, s':>10s}")
    for impl in impls:
        pm = max(p for p in procs if command(impl, p, []) is not None and 4000 % p == 0)
        for T in (1, 2, 5, 10, 30, 100):
            t = median_time(impl, pm, light + ["--sync", T], ns.repeats)
            print(f"{impl:10s} {pm:3d} {T:4d} {t:10.4f}")
            rows.append(dict(kind="sync", impl=impl, P=pm, T=T, time=t, speedup="", efficiency=""))

    with open("bench_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "impl", "P", "T", "time", "speedup", "efficiency"])
        w.writeheader(); w.writerows(rows)
    print("\nСохранено: bench_results.csv")


if __name__ == "__main__":
    main()
