/*
 * cметод кросс-энтропии, C + Linux pthreads.
 *
 * Каждый поток: свой генератор, своя копия распределения (mu, sigma),
 * локальная выборка и отбор элиты. Синхронизация каждые T итераций:
 *   1) каждый поток кладёт свои суммы по элите в свой слот общего массива;
 *   2) барьер;
 *   3) каждый поток сам суммирует слоты в порядке 0..P-1 (детерминированно);
 *   4) второй барьер — чтобы быстрый поток не перезаписал слот, пока медленный читает.
 *
 * Сборка: gcc -O2 -pthread cem_pthreads.c -o cem_pthreads -lm
 * Запуск: ./cem_pthreads --threads 4 --pop 2000 --iters 60
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <time.h>
#include "cem_common.h"

typedef struct {
    int tid, nthreads;
    const cem_params *p;
    pthread_barrier_t *bar;
    double *slots;      /* nthreads * 2 * dim */
    double *mu_out;     /* результат (пишет поток 0) */
} targ_t;

static void *worker(void *arg)
{
    targ_t *a = (targ_t *)arg;
    const cem_params *p = a->p;
    const int d = p->dim, P = a->nthreads;
    const int n_loc = p->pop / P, k_loc = cem_k_loc(p, n_loc);

    rng_t rng;  rng_seed(&rng, p->seed, (uint64_t)a->tid);
    cem_ws ws;  cem_ws_init(&ws, n_loc, k_loc, d);
    double mu[MAX_DIM], sigma[MAX_DIM], s1[MAX_DIM], s2[MAX_DIM], g[2 * MAX_DIM];
    cem_init_dist(p, mu, sigma);

    for (int it = 0; it < p->iters; it++) {
        cem_local_step(p, &ws, &rng, mu, sigma, s1, s2);

        if (cem_is_sync(p, it)) {
            double *my = a->slots + (size_t)a->tid * 2 * d;
            memcpy(my, s1, d * sizeof(double));
            memcpy(my + d, s2, d * sizeof(double));
            pthread_barrier_wait(a->bar);                 /* все слоты записаны */

            memset(g, 0, 2 * d * sizeof(double));
            for (int t = 0; t < P; t++) {
                const double *sl = a->slots + (size_t)t * 2 * d;
                for (int i = 0; i < 2 * d; i++) g[i] += sl[i];
            }
            cem_update(d, g, g + d, (double)k_loc * P, p->sigma_min, mu, sigma);
            pthread_barrier_wait(a->bar);                 /* все прочитали слоты */
        } else {
            cem_update(d, s1, s2, (double)k_loc, p->sigma_min, mu, sigma);
        }
    }
    if (a->tid == 0) memcpy(a->mu_out, mu, d * sizeof(double));
    cem_ws_free(&ws);
    return NULL;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv)
{
    cem_params p;
    if (cem_parse_args(argc, argv, &p)) return 1;
    const int P = p.threads;
    if (p.pop % P != 0) {
        fprintf(stderr, "error: --pop (%d) must be divisible by --threads (%d)\n", p.pop, P);
        return 1;
    }

    pthread_t *th = (pthread_t *)malloc(P * sizeof(pthread_t));
    targ_t *args = (targ_t *)malloc(P * sizeof(targ_t));
    double *slots = (double *)calloc((size_t)P * 2 * p.dim, sizeof(double));
    double mu[MAX_DIM];
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, P);

    double t0 = now();
    for (int t = 0; t < P; t++) {
        args[t] = (targ_t){ t, P, &p, &bar, slots, mu };
        if (pthread_create(&th[t], NULL, worker, &args[t])) { perror("pthread_create"); return 2; }
    }
    for (int t = 0; t < P; t++) pthread_join(th[t], NULL);
    double t1 = now();

    cem_print_result("pthreads", P, &p, mu, t1 - t0);
    pthread_barrier_destroy(&bar);
    free(th); free(args); free(slots);
    return 0;
}
