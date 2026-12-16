CC      ?= gcc
MPICC   ?= mpicc
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra

all: cem_pthreads cem_omp cem_mpi

cem_pthreads: cem_pthreads.c cem_common.h
	$(CC) $(CFLAGS) -pthread -o $@ $< -lm

cem_omp: cem_omp.c cem_common.h
	$(CC) $(CFLAGS) -fopenmp -o $@ $< -lm

cem_mpi: cem_mpi.c cem_common.h
	$(MPICC) $(CFLAGS) -o $@ $< -lm

test: all
	python3 run_tests.py

clean:
	rm -f cem_pthreads cem_omp cem_mpi
