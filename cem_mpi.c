/*
 * метод кросс-энтропии, C + MPI.
 *
 * Каждый процесс: свой генератор, своя копия распределения (mu, sigma),
 * локальная выборка и отбор элиты. Каждые T итераций выполняется ОДИН вызов
 * MPI_Allreduce(MPI_SUM) над вектором из 2*d сумм (sum x, sum x^2 по элите);
 * после него у всех процессов одинаковое новое распределение.
 *
 * Сборка: mpicc -O2 cem_mpi.c -o cem_mpi -lm
 * Запуск: mpirun -np 4 ./cem_mpi --pop 2000 --iters 60
 */
#include <mpi.h>
#include "cem_common.h"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    cem_params p;
    int bad = cem_parse_args(argc, argv, &p);
    if (!bad && p.pop % size != 0) {
        if (rank == 0)
            fprintf(stderr, "error: --pop (%d) must be divisible by number of processes (%d)\n",
                    p.pop, size);
        bad = 1;
    }
    if (bad) { MPI_Finalize(); return 1; }

    const int d = p.dim;
    const int n_loc = p.pop / size, k_loc = cem_k_loc(&p, n_loc);

    rng_t rng;  rng_seed(&rng, p.seed, (uint64_t)rank);
    cem_ws ws;  cem_ws_init(&ws, n_loc, k_loc, d);
    double mu[MAX_DIM], sigma[MAX_DIM], s1[MAX_DIM], s2[MAX_DIM], g[2 * MAX_DIM];
    cem_init_dist(&p, mu, sigma);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int it = 0; it < p.iters; it++) {
        cem_local_step(&p, &ws, &rng, mu, sigma, s1, s2);

        if (cem_is_sync(&p, it)) {
            memcpy(g, s1, d * sizeof(double));
            memcpy(g + d, s2, d * sizeof(double));
            MPI_Allreduce(MPI_IN_PLACE, g, 2 * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            cem_update(d, g, g + d, (double)k_loc * size, p.sigma_min, mu, sigma);
        } else {
            cem_update(d, s1, s2, (double)k_loc, p.sigma_min, mu, sigma);
        }
    }

    double t1 = MPI_Wtime(), dt = t1 - t0, dt_max;
    MPI_Reduce(&dt, &dt_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) cem_print_result("mpi_c", size, &p, mu, dt_max);

    cem_ws_free(&ws);
    MPI_Finalize();
    return 0;
}
