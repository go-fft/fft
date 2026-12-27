/* Reduced harness: FFTW backward (unscaled, and + 1/n loop) and forward at one
 * size, same input as benchmarks/cbench/fftw_bench.c, FFTW_MEASURE, best of
 * many 50 ms batches. Usage: bwd1296 <n> */
#include <complex.h>
#include <fftw3.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static long n;
static fftw_complex *in, *out;
static fftw_plan plan;
static int scaled;

static void once(void) {
    fftw_execute(plan);
    if (scaled) {
        double s = 1.0 / (double)n;
        double *o = (double *)out;
        for (long i = 0; i < 2 * n; i++) o[i] *= s;
    }
}

static double best(void) {
    double b = 1e30;
    for (int r = 0; r < 40; r++) {
        long it = 0;
        double t0 = now_s(), dt;
        do {
            for (int k = 0; k < 64; k++) once();
            it += 64;
            dt = now_s() - t0;
        } while (dt < 0.05);
        double ns = dt / it * 1e9;
        if (ns < b) b = ns;
    }
    return b;
}

static void run(const char *name, int sign, int sc) {
    in = fftw_malloc(sizeof(fftw_complex) * n);
    out = fftw_malloc(sizeof(fftw_complex) * n);
    plan = fftw_plan_dft_1d(n, in, out, sign, FFTW_MEASURE);
    for (long i = 0; i < n; i++)
        in[i] = ((i * 7 + 1) % 13) * 0.1 + I * (((i * 3 + 2) % 11) * 0.1);
    scaled = sc;
    double r[3];
    for (int k = 0; k < 3; k++) r[k] = best();
    printf("%s n=%ld ns/op: %.1f %.1f %.1f\n", name, n, r[0], r[1], r[2]);
    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);
}

int main(int argc, char **argv) {
    n = argc > 1 ? atol(argv[1]) : 1296;
    printf("FFTW %s\n", fftw_version);
    run("forward", FFTW_FORWARD, 0);
    run("backward_unscaled", FFTW_BACKWARD, 0);
    run("backward_plus_1/n_loop", FFTW_BACKWARD, 1);
    return 0;
}
