/*
 * общее ядро метода кросс-энтропии
 * для трёх C-реализаций (pthreads, MPI, OpenMP)
 */
#ifndef CEM_COMMON_H
#define CEM_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAX_DIM 512

typedef struct {
    int      dim;        /* размерность d                                   */
    int      pop;        /* общий размер выборки N (делится между воркерами) */
    double   elite;      /* доля элиты rho                                  */
    int      meas;       /* число замеров M в одной точке (усреднение)      */
    int      iters;      /* число итераций CEM                              */
    int      sync;       /* период синхронизации T (в итерациях)            */
    double   noise;      /* СКО аддитивного шума одного замера              */
    int      func;       /* 0 сфера, 1 Растригин, 2 Розенброк               */
    uint64_t seed;       /* базовое зерно                                   */
    double   sigma_min;  /* нижняя граница СКО (защита от вырождения)       */
    int      threads;    /* число потоков (pthreads / OpenMP)               */
} cem_params;

static void cem_defaults(cem_params *p)
{
    p->dim = 5;  p->pop = 2000;  p->elite = 0.1;  p->meas = 4;
    p->iters = 60;  p->sync = 1;  p->noise = 0.1;  p->func = 0;
    p->seed = 12345;  p->sigma_min = 1e-6;  p->threads = 1;
}

/* Возвращает 0 при успехе, иначе печатает ошибку и возвращает -1. */
static int cem_parse_args(int argc, char **argv, cem_params *p)
{
    cem_defaults(p);
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        if (i + 1 >= argc) { fprintf(stderr, "no value for %s\n", k); return -1; }
        const char *v = argv[++i];
        if      (!strcmp(k, "--dim"))       p->dim = atoi(v);
        else if (!strcmp(k, "--pop"))       p->pop = atoi(v);
        else if (!strcmp(k, "--elite"))     p->elite = atof(v);
        else if (!strcmp(k, "--meas"))      p->meas = atoi(v);
        else if (!strcmp(k, "--iters"))     p->iters = atoi(v);
        else if (!strcmp(k, "--sync"))      p->sync = atoi(v);
        else if (!strcmp(k, "--noise"))     p->noise = atof(v);
        else if (!strcmp(k, "--func"))      p->func = atoi(v);
        else if (!strcmp(k, "--seed"))      p->seed = strtoull(v, NULL, 10);
        else if (!strcmp(k, "--sigma_min")) p->sigma_min = atof(v);
        else if (!strcmp(k, "--threads"))   p->threads = atoi(v);
        else { fprintf(stderr, "unknown argument %s\n", k); return -1; }
    }
    if (p->dim < 1 || p->dim > MAX_DIM || (p->func == 2 && p->dim < 2)) {
        fprintf(stderr, "bad --dim\n"); return -1; }
    if (p->pop < 2 || p->meas < 1 || p->iters < 1 || p->sync < 1 ||
        p->elite <= 0.0 || p->elite > 1.0 || p->noise < 0.0 ||
        p->func < 0 || p->func > 2 || p->threads < 1) {
        fprintf(stderr, "bad parameters\n"); return -1; }
    return 0;
}


typedef struct { uint64_t s[4]; int has_spare; double spare; } rng_t;

static inline uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(rng_t *r, uint64_t seed, uint64_t stream)
{
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL ^ (stream + 1) * 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
    r->has_spare = 0;
}

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_next(rng_t *r)
{
    uint64_t *s = r->s;
    uint64_t res = rotl64(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return res;
}

/* равномерное на (0,1) */
static inline double rng_uniform(rng_t *r)
{
    return ((double)(rng_next(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

/* стандартное нормальное (Бокс–Мюллер) */
static inline double rng_gauss(rng_t *r)
{
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u1 = rng_uniform(r), u2 = rng_uniform(r);
    double m = sqrt(-2.0 * log(u1)), a = 2.0 * M_PI * u2;
    r->spare = m * sin(a);
    r->has_spare = 1;
    return m * cos(a);
}


static inline double shift_i(int i) { return 1.0 + 0.25 * (i % 8); }

static inline void func_bounds(int func, double *lo, double *hi)
{
    if      (func == 0) { *lo = -5.0;   *hi = 5.0;   }
    else if (func == 1) { *lo = -5.12;  *hi = 5.12;  }
    else                { *lo = -2.048; *hi = 2.048; }
}

static inline void func_optimum(int func, int d, double *x)
{
    for (int i = 0; i < d; i++) x[i] = (func == 2) ? 1.0 : shift_i(i);
}

/* значение БЕЗ шума; минимум = 0 в точке func_optimum */
static inline double objective(int func, const double *x, int d)
{
    double f = 0.0;
    if (func == 0) {                          /* сфера со сдвигом */
        for (int i = 0; i < d; i++) { double z = x[i] - shift_i(i); f += z * z; }
    } else if (func == 1) {                   /* Растригин со сдвигом */
        for (int i = 0; i < d; i++) {
            double z = x[i] - shift_i(i);
            f += z * z - 10.0 * cos(2.0 * M_PI * z) + 10.0;
        }
    } else {                                  /* Розенброк */
        for (int i = 0; i < d - 1; i++) {
            double a = x[i + 1] - x[i] * x[i], b = 1.0 - x[i];
            f += 100.0 * a * a + b * b;
        }
    }
    return f;
}


typedef struct { double v; int i; } vi_t;

static int cmp_vi(const void *a, const void *b)
{
    double x = ((const vi_t *)a)->v, y = ((const vi_t *)b)->v;
    return (x > y) - (x < y);
}

typedef struct {
    int n_loc, k_loc, dim;
    double *pts;      /* n_loc * dim */
    vi_t   *vals;     /* n_loc       */
} cem_ws;

/* сколько точек получает каждый из p воркеров и сколько элитных точек он отдаёт */
static inline int cem_k_loc(const cem_params *p, int n_loc)
{
    int k = (int)floor(p->elite * n_loc + 0.5);
    return k < 2 ? 2 : (k > n_loc ? n_loc : k);
}

static void cem_ws_init(cem_ws *w, int n_loc, int k_loc, int dim)
{
    w->n_loc = n_loc; w->k_loc = k_loc; w->dim = dim;
    w->pts  = (double *)malloc((size_t)n_loc * dim * sizeof(double));
    w->vals = (vi_t *)malloc((size_t)n_loc * sizeof(vi_t));
    if (!w->pts || !w->vals) { fprintf(stderr, "out of memory\n"); exit(2); }
}

static void cem_ws_free(cem_ws *w) { free(w->pts); free(w->vals); }

/*
 * 1) n_loc раз: x ~ N(mu, diag(sigma^2)), обрезка по границам области;
 * 2) значение в точке = среднее M шумных замеров f(x) + noise * N(0,1)
 *    (усреднение — это и есть метод Монте-Карло для оценки E[f]);
 * 3) выбираем k_loc лучших и возвращаем суммы s1 = sum x, s2 = sum x^2 по ним.
 */
static void cem_local_step(const cem_params *p, cem_ws *w, rng_t *rng,
                           const double *mu, const double *sigma,
                           double *s1, double *s2)
{
    const int d = p->dim;
    double lo, hi;
    func_bounds(p->func, &lo, &hi);

    for (int j = 0; j < w->n_loc; j++) {
        double *x = w->pts + (size_t)j * d;
        for (int i = 0; i < d; i++) {
            double v = mu[i] + sigma[i] * rng_gauss(rng);
            x[i] = v < lo ? lo : (v > hi ? hi : v);
        }
        double acc = 0.0;
        for (int m = 0; m < p->meas; m++)
            acc += objective(p->func, x, d) + p->noise * rng_gauss(rng);
        w->vals[j].v = acc / p->meas;
        w->vals[j].i = j;
    }
    qsort(w->vals, (size_t)w->n_loc, sizeof(vi_t), cmp_vi);

    for (int i = 0; i < d; i++) { s1[i] = 0.0; s2[i] = 0.0; }
    for (int e = 0; e < w->k_loc; e++) {
        const double *x = w->pts + (size_t)w->vals[e].i * d;
        for (int i = 0; i < d; i++) { s1[i] += x[i]; s2[i] += x[i] * x[i]; }
    }
}

/* новое распределение по суммам и числу элитных точек */
static void cem_update(int d, const double *s1, const double *s2, double cnt,
                       double sigma_min, double *mu, double *sigma)
{
    for (int i = 0; i < d; i++) {
        double m = s1[i] / cnt;
        double var = s2[i] / cnt - m * m;
        if (var < 0.0) var = 0.0;
        double s = sqrt(var);
        mu[i] = m;
        sigma[i] = s < sigma_min ? sigma_min : s;
    }
}

static void cem_init_dist(const cem_params *p, double *mu, double *sigma)
{
    double lo, hi;
    func_bounds(p->func, &lo, &hi);
    for (int i = 0; i < p->dim; i++) { mu[i] = 0.5 * (lo + hi); sigma[i] = 0.5 * (hi - lo); }
}

/* нужно ли синхронизироваться на итерации it (последняя итерация — всегда) */
static inline int cem_is_sync(const cem_params *p, int it)
{
    return ((it + 1) % p->sync == 0) || (it == p->iters - 1);
}

/* итог: строка key=value, которую разбирают тесты */
static void cem_print_result(const char *impl, int workers, const cem_params *p,
                             const double *mu, double seconds)
{
    double opt[MAX_DIM], dist = 0.0;
    func_optimum(p->func, p->dim, opt);
    for (int i = 0; i < p->dim; i++) dist += (mu[i] - opt[i]) * (mu[i] - opt[i]);
    printf("RESULT impl=%s workers=%d func=%d dim=%d pop=%d meas=%d iters=%d sync=%d "
           "noise=%g seed=%llu f=%.12e dist=%.12e time=%.6f\n",
           impl, workers, p->func, p->dim, p->pop, p->meas, p->iters, p->sync,
           p->noise, (unsigned long long)p->seed,
           objective(p->func, mu, p->dim), sqrt(dist), seconds);
}

#endif /* CEM_COMMON_H */
