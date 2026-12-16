#!/bin/bash
# sweep.sh threads|mpi — сканирование масштабирования; результаты в scaling_<mode>.csv
set -u
MODE=${1:?usage: sweep.sh threads|mpi}
POP=10080
ITERS=50
MEAS=100
REP=3
OUT=scaling_${MODE}.csv
COMMON="--dim 20 --pop $POP --meas $MEAS --iters $ITERS --noise 0.1 --sync 1"
THREADS="1 2 4 8 12 16 20 24 28 32 40 48"
PROCS="1 2 4 8 12 16 20 24 28 32 40 48 56 70 80 96 112"

echo "impl,P,rep,time,f,dist" > "$OUT"

get() { grep -o "$1=[^ ]*" <<< "$line" | cut -d= -f2; }

collect() {   # collect IMPL P команда...
  local impl=$1 p=$2; shift 2
  for r in $(seq 1 $REP); do
    line=$("$@" --seed "$r" | grep '^RESULT')
    echo "$impl,$p,$r,$(get time),$(get f),$(get dist)" >> "$OUT"
    echo "done $impl P=$p rep=$r time=$(get time)"
  done
}

if [ "$MODE" = threads ]; then
  for P in $THREADS; do
    collect pthreads "$P" ./cem_pthreads --threads "$P" $COMMON
    collect openmp   "$P" ./cem_omp      --threads "$P" $COMMON
  done
elif [ "$MODE" = mpi ]; then
  for P in $PROCS; do
    collect mpi_c  "$P" mpirun -np "$P" ./cem_mpi $COMMON
  done
else
  echo "unknown mode: $MODE"; exit 1
fi
echo "Готово: $OUT"