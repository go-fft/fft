# go-fft v0.52.0 vs FFTW 3.3.10 on fractal (Zen 4, 7950X)

Measurement only (campaign go-fft/fft#162). go-fft tag v0.52.0 (merge 75a1d22c), default path
(`Plan.FFT`, `Plan32.FFT`, `RealPlan.RFFT` into the caller's dst, `PlanN.FFT`).
FFTW 3.3.10 static, FFTW_MEASURE, wisdom re-imported so every round runs the same plan:
avx2 build (`--enable-sse2 --enable-avx --enable-avx2 --enable-fma`) and avx512 build
(`--enable-avx512`). Float rows use `--enable-float` builds of both flavours (the avx2 float
build was made for this sweep). Spectrogram = 16384 samples, segment 256, overlap 128, Hann,
one `plan_many_dft_r2c` of 127 frames plus window product and |X|^2 loop, as in #123.

Method: every sample is a fresh process under `taskset -c 5` (SMT sibling cpu 21 idle),
min of 3 batches of 100 ms, median of 10 rounds, implementation order rotated each round.
1-min load at round starts 1.97 to 2.92 (below the 8 limit). Harness: `benchmarks/cbench/`
(`fftw_sweep.c`, `gosweep`, `sweepdrv`, `sweeptab`). Raw data: `run1.tsv`.
`r2cone` = the allocating `RFFT(x)` (#125's row); `r2c` = `RealPlan.RFFT`.

## Table (first run, core 5)

| n | kind | go ns | FFTW-avx2 ns | FFTW-avx512 ns | go/avx2 | go/avx512 | rounds |
|---|---|---|---|---|---|---|---|
| 64 | c2c | 40.0 | 38.1 | 35.7 | 1.050 | 1.120 | 10 |
| 128 | c2c | 83.6 | 78.2 | 64.6 | 1.069 | 1.294 | 10 |
| 256 | c2c | 132.6 | 149.5 | 135.7 | 0.887 | 0.977 | 10 |
| 512 | c2c | 354.4 | 343.0 | 310.7 | 1.033 | 1.141 | 10 |
| 1024 | c2c | 764.7 | 812.0 | 738.5 | 0.942 | 1.035 | 10 |
| 2048 | c2c | 1894.1 | 2121.6 | 1811.2 | 0.893 | 1.046 | 10 |
| 4096 | c2c | 5320.3 | 6086.4 | 5255.8 | 0.874 | 1.012 | 10 |
| 8192 | c2c | 11664.5 | 12438.2 | 10777.7 | 0.938 | 1.082 | 10 |
| 16384 | c2c | 24414.6 | 28015.1 | 24066.2 | 0.871 | 1.014 | 10 |
| 32768 | c2c | 59779.2 | 66961.7 | 56368.8 | 0.893 | 1.061 | 10 |
| 65536 | c2c | 130889.5 | 158031.0 | 137830.0 | 0.828 | 0.950 | 10 |
| 1000 | c2c | 1034.5 | 1143.8 | 1001.6 | 0.904 | 1.033 | 10 |
| 1080 | c2c | 1014.9 | 1317.0 | 1071.4 | 0.771 | 0.947 | 10 |
| 1296 | c2c | 1464.9 | 1645.3 | 1330.3 | 0.890 | 1.101 | 10 |
| 1440 | c2c | 1370.4 | 1639.4 | 1330.9 | 0.836 | 1.030 | 10 |
| 1920 | c2c | 1737.3 | 2080.7 | 1815.0 | 0.835 | 0.957 | 10 |
| 2160 | c2c | 2165.6 | 2616.7 | 2150.2 | 0.828 | 1.007 | 10 |
| 3000 | c2c | 3544.4 | 3776.2 | 3254.2 | 0.939 | 1.089 | 10 |
| 6000 | c2c | 7326.9 | 8469.3 | 7075.9 | 0.865 | 1.035 | 10 |
| 10000 | c2c | 13247.7 | 16264.7 | 14139.4 | 0.815 | 0.937 | 10 |
| 47 | c2c | 183.6 | 315.1 | 313.4 | 0.583 | 0.586 | 10 |
| 1009 | c2c | 6459.0 | 11062.5 | 10936.9 | 0.584 | 0.591 | 10 |
| 10007 | c2c | 85976.7 | 264512.6 | 270586.9 | 0.325 | 0.318 | 10 |
| 1125 | r2c | 2096.0 | 2266.7 | 2224.9 | 0.925 | 0.942 | 10 |
| 2160 | r2c | 1329.0 | 1504.2 | 1407.0 | 0.884 | 0.945 | 10 |
| 4096 | r2c | 2493.1 | 2748.3 | 2524.3 | 0.907 | 0.988 | 10 |
| 1125 | r2cone | 2382.0 | 2229.8 | 2246.1 | 1.068 | 1.061 | 10 |
| 256x256 | 2d | 145916.8 | 151378.5 | 135248.8 | 0.964 | 1.079 | 10 |
| 16384 | spec | 25459.4 | 24927.1 | 25533.4 | 1.021 | 0.997 | 10 |
| 1000 | c2c32 | 632.4 | 718.8 | 709.5 | 0.880 | 0.891 | 10 |
| 1080 | c2c32 | 750.7 | 788.8 | 736.2 | 0.952 | 1.020 | 10 |
| 6000 | c2c32 | 5035.8 | 5336.6 | 5163.3 | 0.944 | 0.975 | 10 |

## Rows above 1.05 of avx512, re-measured in fresh processes on another core (7) and again on core 5

All nine hold (`table_re_c5.md`, `table_re_c7.md`, 10 rounds each; order rotated per round).
Ranked worst first by the re-measured go/avx512 (core 5 / core 7), avx2 ratio beside:

| n | kind | go/avx512 c5 | go/avx512 c7 | go/avx2 c5 / c7 |
|---|---|---|---|---|
| 128 | c2c | 1.296 | 1.216 | 1.068 / 1.067 |
| 64 | c2c | 1.140 | 1.138 | 1.058 / 1.066 |
| 1296 | c2c | 1.117 | 1.117 | 0.921 / 0.904 |
| 512 | c2c | 1.115 | 1.100 | 1.034 / 1.032 |
| 3000 | c2c | 1.109 | 1.083 | 0.932 / 0.947 |
| 32768 | c2c | 1.074 | 1.097 | 0.898 / 0.898 |
| 8192 | c2c | 1.095 | 1.075 | 0.944 / 0.930 |
| 256x256 | 2d | 1.092 | 1.078 | 0.972 / 0.956 |
| 1125 | r2cone | 1.065 | 1.071 | 1.063 / 1.045 |

Reading: small powers of two (64, 128, 512) are behind FFTW avx2 too (kernel quality). 1296, 3000,
8192, 32768 and 2D 256 beat avx2 and trail only avx512 (ISA lever: 512-bit passes).
r2cone 1125 is the allocation of the result slice (RealPlan.RFFT at 1125 is 0.94).

## Issues at v0.52.0

- #123 Spectrogram: 0.997 of avx512 (1.021 of avx2), was 1.61. Resolved.
- #124 PlanN 256x256: 1.079 of avx512 (1.092 / 1.078 re-measured), 0.964 of avx2, was 1.11. Still above 1.05, smaller.
- #125 RFFT 1125: allocating `RFFT(x)` 1.061 (1.065 / 1.071 re-measured), `RealPlan.RFFT` 0.942, was 1.13. Gap is only the result allocation.
