#!/usr/bin/env python3
"""
набор тестов корректности для всех реализаций CEM.

Проверяются: cem_pthreads, cem_omp, cem_mpi (C + MPI), cem_mpi.py (Python + MPI)
и последовательная эталонная модель reference_model.py.

Тесты:
  T0  некорректные аргументы (pop не делится на число воркеров) -> ненулевой код возврата
  T1  сходимость без шума: сфера, ||x - x*|| < 1e-3 и f < 1e-6 для всех P
  T2  согласованность C-реализаций: при одинаковых seed и P pthreads / OpenMP / MPI
      дают один результат с допуском (разные только порядок суммирования float)
  T3  статистика: среднее и разброс log10(f) по R прогонам совпадают с эталонной
      моделью и между P=1 и P>1 (допуск: z-критерий + небольшая абсолютная ошибка)
  T4  частота синхронизации T in {1, 5, 20}: метод сходится при любом T
  T5  Монте-Карло усреднение: при M=16 замеров ошибка меньше, чем при M=1
  T6  Растригин (много локальных минимумов): статистика совпадает с эталоном

Запуск:  python3 run_tests.py [--procs 1,2,4] [--runs 20] [--impls pthreads,openmp,mpi_c,mpi_py]
"""
import argparse
import math
import os
import re
import shlex
import shutil
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
MPIRUN = os.environ.get("MPIRUN", "mpirun")
MPIRUN_FLAGS = shlex.split(os.environ.get("MPIRUN_FLAGS", ""))
TIMEOUT = 300

def _launch(p):
    if MPIRUN == "":
        return [] if p == 1 else None
    return [MPIRUN] + MPIRUN_FLAGS + ["-np", str(p)]


def command(impl, p, args):
    a = [str(x) for x in args]
    if impl == "pthreads":
        return [os.path.join(HERE, "cem_pthreads"), "--threads", str(p)] + a
    if impl == "openmp":
        return [os.path.join(HERE, "cem_omp"), "--threads", str(p)] + a
    if impl == "mpi_c":
        l = _launch(p)
        return None if l is None else l + [os.path.join(HERE, "cem_mpi")] + a
    if impl == "mpi_py":
        l = _launch(p)
        return None if l is None else l + [PY, os.path.join(HERE, "cem_mpi.py")] + a
    if impl == "reference":
        return [PY, os.path.join(HERE, "reference_model.py"), "--workers", str(p)] + a
    raise ValueError(impl)


def run_raw(impl, p, args):
    cmd = command(impl, p, args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, cwd=HERE)


def run(impl, p, args):
    """Запуск и разбор строки RESULT -> dict с числами."""
    r = run_raw(impl, p, args)
    if r.returncode != 0:
        raise RuntimeError(f"{impl} p={p} failed (code {r.returncode}): {r.stderr.strip()}")
    m = re.search(r"^RESULT .*$", r.stdout, re.M)
    if not m:
        raise RuntimeError(f"{impl} p={p}: no RESULT line:\n{r.stdout}\n{r.stderr}")
    d = dict(re.findall(r"(\w+)=(\S+)", m.group(0)))
    return {"f": float(d["f"]), "dist": float(d["dist"]), "time": float(d["time"])}


def available(impls):
    ok = []
    for impl in impls:
        if impl in ("pthreads", "openmp", "mpi_c"):
            exe = {"pthreads": "cem_pthreads", "openmp": "cem_omp", "mpi_c": "cem_mpi"}[impl]
            if not os.path.exists(os.path.join(HERE, exe)):
                print(f"[skip] {impl}: нет бинарника {exe} (запустите make)")
                continue
        if impl.startswith("mpi"):
            if MPIRUN and not shutil.which(MPIRUN):
                print(f"[skip] {impl}: не найден {MPIRUN}")
                continue
            if impl == "mpi_py":
                chk = subprocess.run([PY, "-c", "import mpi4py, numpy"], capture_output=True)
                if chk.returncode != 0:
                    print("[skip] mpi_py: нет mpi4py/numpy")
                    continue
        ok.append(impl)
    return ok

def lg(f):
    return math.log10(f + 1e-12)


def sample(impl, p, args, runs, key="f", seed0=1):
    xs = []
    for s in range(seed0, seed0 + runs):
        r = run(impl, p, list(args) + ["--seed", s])
        xs.append(lg(r["f"]) if key == "f" else r["dist"])
    return xs


def same_distribution(a, b, z=3.0, abs_tol=0.15):
    """Средние совпадают с допуском: |ma-mb| <= z*SE + abs_tol (шкала log10 f)."""
    ma, mb = st.mean(a), st.mean(b)
    se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
    ok = abs(ma - mb) <= z * se + abs_tol
    return ok, f"mean {ma:.3f} vs {mb:.3f}, sd {st.stdev(a):.3f} vs {st.stdev(b):.3f}, " \
               f"|diff|={abs(ma-mb):.3f} <= {z*se+abs_tol:.3f}"

RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""))


def section(title):
    print(f"\n{title}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", default="1,2,4")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--impls", default="pthreads,openmp,mpi_c,mpi_py")
    ns = ap.parse_args()
    procs = [int(x) for x in ns.procs.split(",")]
    impls = available(ns.impls.split(","))
    R = ns.runs
    if not impls:
        print("нет доступных реализаций"); return 2
    print(f"Реализации: {', '.join(impls)}; P = {procs}; прогонов на статистику: {R}")

    base = ["--dim", 5, "--pop", 2000, "--elite", 0.1, "--meas", 4, "--iters", 60]

    def runnable(impl, p):
        return command(impl, p, []) is not None

    # T0
    section("T0: некорректные аргументы")
    for impl in impls:
        p = 3
        if not runnable(impl, p):
            continue
        r = run_raw(impl, p, ["--pop", 2000])           # 2000 не делится на 3
        check(f"{impl}: pop не делится на {p} -> ошибка", r.returncode != 0)

    # T1
    section("T1: сходимость без шума (сфера), допуск по расстоянию и значению")
    for impl in impls:
        for p in procs:
            if not runnable(impl, p):
                continue
            r = run(impl, p, base + ["--noise", 0, "--seed", 1])
            check(f"{impl} P={p}", r["dist"] < 1e-3 and r["f"] < 1e-6,
                  f"dist={r['dist']:.2e}, f={r['f']:.2e}")

    # T2
    section("T2: согласованность C-реализаций при одинаковых seed и P")
    cimpls = [i for i in ("pthreads", "openmp", "mpi_c") if i in impls]
    if len(cimpls) >= 2:
        for p in procs:
            if not all(runnable(i, p) for i in cimpls):
                continue
            ok_all, worst = True, 0.0
            for seed in (1, 2, 3):
                fs = [run(i, p, base + ["--noise", 0.1, "--seed", seed])["f"] for i in cimpls]
                ref = fs[0]
                for f in fs[1:]:
                    err = abs(f - ref) - (1e-6 + 1e-3 * abs(ref))
                    worst = max(worst, abs(f - ref))
                    ok_all &= err <= 0
            check(f"P={p}: {' / '.join(cimpls)}", ok_all, f"max |df|={worst:.2e}")
    else:
        print("  (нужно минимум две C-реализации — пропуск)")

    # T3
    section(f"T3: статистика по {R} прогонам (сфера, шум 0.1): реализация vs эталонная модель")
    noisy = base + ["--noise", 0.1]
    for p in procs:
        ref = sample("reference", p, noisy, R)
        for impl in impls:
            if not runnable(impl, p):
                continue
            xs = sample(impl, p, noisy, R)
            ok, info = same_distribution(xs, ref)
            check(f"{impl} P={p} vs reference", ok, info)
    section("T3b: независимость качества от числа воркеров (P=1 vs максимальное P)")
    for impl in impls:
        pm = max(p for p in procs if runnable(impl, p))
        if pm == 1:
            continue
        a, b = sample(impl, 1, noisy, R), sample(impl, pm, noisy, R)
        ok, info = same_distribution(a, b)
        check(f"{impl}: P=1 vs P={pm}", ok, info)

    # T4
    section("T4: период синхронизации T (шум 0.1, среднее log10 f по 5 прогонам < -2)")
    for impl in impls:
        pm = max(p for p in procs if runnable(impl, p))
        for T in (1, 5, 20):
            xs = sample(impl, pm, noisy + ["--sync", T], 5)
            check(f"{impl} P={pm} T={T}", st.mean(xs) < -2.0, f"mean log10 f = {st.mean(xs):.2f}")

    # T5
    section("T5: усреднение замеров (Монте-Карло): M=16 точнее, чем M=1 (шум 2.0)")
    heavy = ["--dim", 5, "--pop", 2000, "--elite", 0.1, "--iters", 60, "--noise", 2.0]
    for impl in impls:
        pm = max(p for p in procs if runnable(impl, p))
        d1 = st.mean(sample(impl, pm, heavy + ["--meas", 1], 10, key="dist"))
        d16 = st.mean(sample(impl, pm, heavy + ["--meas", 16], 10, key="dist"))
        check(f"{impl} P={pm}", d16 < 0.7 * d1, f"mean dist M=1: {d1:.3f}, M=16: {d16:.3f}")

    # T6
    section("T6: функция Растригина (много локальных минимумов)")
    rast = noisy + ["--func", 1]
    for p in procs:
        ref = sample("reference", p, rast, R)
        for impl in impls:
            if not runnable(impl, p):
                continue
            xs = sample(impl, p, rast, R)
            ok, info = same_distribution(xs, ref)
            check(f"{impl} P={p} vs reference", ok, info)

    n_fail = RESULTS.count(False)
    print(f"\nИтого: {len(RESULTS) - n_fail} из {len(RESULTS)} тестов пройдено")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
