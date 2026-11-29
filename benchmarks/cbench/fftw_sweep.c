/* Single-case native-FFTW runner for the go-fft vs FFTW sweep (Zen 4).
 *
 * Usage: fftw_sweep <kind> <n> [ms]
 *   kind: c2c   n          complex FFT, out of place, forward
 *         r2c   n          real FFT, out of place
 *         2d    n          n x n complex FFT (fftw_plan_dft_2d)
 *         spec  n          Spectrogram: n samples, segment 256, overlap 128,
 *                          Hann window, one plan_many r2c of all frames,
 *                          then |X|^2 * scale (same work as the go-fft call)
 * Build with -DFLT for single precision (c2c only is meaningful).
 * Env WIS=<file>: FFTW wisdom imported before planning and exported after, so
 * every round of a sweep runs the SAME plan and planning cost cancels.
 * Env FFTW_PRINT_PLAN=1 prints the plan tree on stderr.
 * Prints "<ns/op>" (min of 3 batches of ~ms/3 each) on stdout.
 */
#include <complex.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef FLT
#define R float
#define F(x) fftwf_##x
#else
#define R double
#define F(x) fftw_##x
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static F(plan) plan;
static R *psd, *win, *sig, *rin;
static F(complex) *cout;
static long nframes, seg = 256, hop = 128, bins = 129;
static int spec;

static void run(void) {
    if (!spec) { F(execute)(plan); return; }
    for (long f = 0; f < nframes; f++)
        for (long i = 0; i < seg; i++) rin[f * seg + i] = sig[f * hop + i] * win[i];
    F(execute)(plan);
    for (long f = 0; f < nframes; f++)
        for (long k = 0; k < bins; k++) {
            R re = ((R *)cout)[2 * (f * bins + k)], im = ((R *)cout)[2 * (f * bins + k) + 1];
            R p = re * re + im * im;
            psd[f * bins + k] = (k == 0 || k == bins - 1) ? p * 0.001 : p * 2 * 0.001;
        }
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *kind = argv[1];
    long n = atol(argv[2]);
    double ms = argc > 3 ? atof(argv[3]) : 300;
    const char *wis = getenv("WIS");
    if (wis) F(import_wisdom_from_filename)(wis);
    unsigned fl = FFTW_MEASURE;
    F(complex) *in = NULL, *out = NULL;
    R *rr = NULL;
    if (!strcmp(kind, "c2c")) {
        in = F(malloc)(sizeof(F(complex)) * n);
        out = F(malloc)(sizeof(F(complex)) * n);
        plan = F(plan_dft_1d)(n, in, out, FFTW_FORWARD, fl);
        for (long i = 0; i < n; i++)
            in[i] = ((i * 7 + 1) % 13) * 0.1 + I * (((i * 3 + 2) % 11) * 0.1);
    } else if (!strcmp(kind, "2d")) {
        in = F(malloc)(sizeof(F(complex)) * n * n);
        out = F(malloc)(sizeof(F(complex)) * n * n);
        plan = F(plan_dft_2d)(n, n, in, out, FFTW_FORWARD, fl);
        for (long i = 0; i < n * n; i++)
            in[i] = ((i * 7 + 1) % 13) * 0.1 + I * (((i * 3 + 2) % 11) * 0.1);
    } else if (!strcmp(kind, "r2c")) {
        rr = F(malloc)(sizeof(R) * n);
        out = F(malloc)(sizeof(F(complex)) * (n / 2 + 1));
        plan = F(plan_dft_r2c_1d)(n, rr, out, fl);
        for (long i = 0; i < n; i++) rr[i] = ((i * 7 + 1) % 13) * 0.1;
    } else if (!strcmp(kind, "spec")) {
        spec = 1;
        nframes = (n - seg) / hop + 1;
        sig = F(malloc)(sizeof(R) * n);
        win = F(malloc)(sizeof(R) * seg);
        rin = F(malloc)(sizeof(R) * seg * nframes);
        cout = F(malloc)(sizeof(F(complex)) * bins * nframes);
        psd = F(malloc)(sizeof(R) * bins * nframes);
        int ns = (int)seg;
        plan = F(plan_many_dft_r2c)(1, &ns, (int)nframes, rin, NULL, 1, (int)seg, cout, NULL, 1, (int)bins, fl);
        for (long i = 0; i < n; i++) sig[i] = ((i * 7 + 1) % 13) * 0.1;
        for (long i = 0; i < seg; i++) win[i] = 0.5 - 0.5 * cos(2 * M_PI * i / seg);
    } else return 2;
    if (!plan) return 3;
    if (getenv("FFTW_PRINT_PLAN")) { F(fprint_plan)(plan, stderr); fprintf(stderr, "\n"); }
    if (wis) F(export_wisdom_to_filename)(wis);
    for (int i = 0; i < 50; i++) run();
    long iters = 1;
    double dt;
    for (;;) {
        double t0 = now_s();
        for (long i = 0; i < iters; i++) run();
        dt = now_s() - t0;
        if (dt >= ms / 3000.0 || iters > (1L << 28)) break;
        iters *= 2;
    }
    double best = 1e30;
    for (int b = 0; b < 3; b++) {
        double t0 = now_s();
        for (long i = 0; i < iters; i++) run();
        double d = (now_s() - t0) / iters;
        if (d < best) best = d;
    }
    printf("%.1f\n", best * 1e9);
    return 0;
}
