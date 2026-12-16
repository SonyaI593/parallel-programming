/*
 * метод кросс-энтропии, C + OpenMP.
 *
 * Параллельная область создаётся один раз, цикл по итерациям — внутри неё
 * (потоки живут всё время, как в MPI-версии). Синхронизация та же, что и в
 * pthreads-версии: слоты + #pragma omp barrier. Суммирование слотов идёт в
 * фиксированном порядке, поэтому результат не зависит от порядка прихода потоков
 * (в отличие от #pragma omp critical / atomic).
 *
 * Сборка: gcc -O2 -fopenmp cem_omp.c -o cem_omp -lm
 * Запуск: ./cem_omp --threads 4 --pop 2000 --iters 60
 */
#include <omp.h>
#include "cem_common.h"

int main(int argc, char **argv)
{
    cem_params p;
    if (cem_parse_args(argc, argv, &p)) return 1;
    const int P = p.threads, d = p.dim;
    if (p.pop % P != 0) {
        fprintf(stderr, "error: --pop (%d) must be divisible by --threads (%d)\n", p.pop, P);
        return 1;
    }
    const int n_loc = p.pop / P, k_loc = cem_k_loc(&p, n_loc);

    double *slots = (double *)calloc((size_t)P * 2 * d, sizeof(double));
    double mu_out[MAX_DIM];

    double t0 = omp_get_wtime();
    #pragma omp parallel num_threads(P)
    {
        const int tid = omp_get_thread_num();
        rng_t rng;  rng_seed(&rng, p.seed, (uint64_t)tid);
        cem_ws ws;  cem_ws_init(&ws, n_loc, k_loc, d);
        double mu[MAX_DIM], sigma[MAX_DIM], s1[MAX_DIM], s2[MAX_DIM], g[2 * MAX_DIM];
        cem_init_dist(&p, mu, sigma);

        for (int it = 0; it < p.iters; it++) {
            cem_local_step(&p, &ws, &rng, mu, sigma, s1, s2);

            if (cem_is_sync(&p, it)) {
                double *my = slots + (size_t)tid * 2 * d;
                memcpy(my, s1, d * sizeof(double));
                memcpy(my + d, s2, d * sizeof(double));
                #pragma omp barrier                       /* все слоты записаны */

                memset(g, 0, 2 * d * sizeof(double));
                for (int t = 0; t < P; t++) {
                    const double *sl = slots + (size_t)t * 2 * d;
                    for (int i = 0; i < 2 * d; i++) g[i] += sl[i];
                }
                cem_update(d, g, g + d, (double)k_loc * P, p.sigma_min, mu, sigma);
                #pragma omp barrier                       /* все прочитали слоты */
            } else {
                cem_update(d, s1, s2, (double)k_loc, p.sigma_min, mu, sigma);
            }
        }
        if (tid == 0) memcpy(mu_out, mu, d * sizeof(double));
        cem_ws_free(&ws);
    }
    double t1 = omp_get_wtime();

    cem_print_result("openmp", P, &p, mu_out, t1 - t0);
    free(slots);
    return 0;
}
