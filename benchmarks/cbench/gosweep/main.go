// Command gosweep times one go-fft case in a fresh process, the counterpart of
// fftw_sweep.c: same inputs, same timing loop (min of 3 batches of ~ms/3).
//
//	gosweep <kind> <n> [ms]
//
// kinds: c2c (Plan.FFT), c2c32 (Plan32.FFT), r2c (RealPlan.RFFT, caller's dst),
// r2cone (RFFT(x), allocating), 2d (PlanN(n,n).FFT), spec (Spectrogram of n
// samples, segment 256, overlap 128, Hann).
package main

import (
	"fmt"
	"os"
	"strconv"
	"time"

	fft "github.com/go-fft/fft"
)

var sink float64

func main() {
	if len(os.Args) < 3 {
		os.Exit(2)
	}
	kind := os.Args[1]
	n, _ := strconv.Atoi(os.Args[2])
	ms := 300.0
	if len(os.Args) > 3 {
		ms, _ = strconv.ParseFloat(os.Args[3], 64)
	}
	var run func()
	cin := func(m int) []complex128 {
		x := make([]complex128, m)
		for i := range x {
			x[i] = complex(float64((i*7+1)%13)*0.1, float64((i*3+2)%11)*0.1)
		}
		return x
	}
	switch kind {
	case "c2c":
		p := fft.NewPlan(n)
		src, dst := cin(n), make([]complex128, n)
		run = func() { p.FFT(dst, src) }
	case "c2c32":
		p := fft.NewPlan32(n)
		src, dst := make([]complex64, n), make([]complex64, n)
		for i := range src {
			src[i] = complex(float32((i*7+1)%13)*0.1, float32((i*3+2)%11)*0.1)
		}
		run = func() { p.FFT(dst, src) }
	case "r2c", "r2cone":
		x := make([]float64, n)
		for i := range x {
			x[i] = float64((i*7+1)%13) * 0.1
		}
		if kind == "r2c" {
			p := fft.NewRealPlan(n)
			dst := make([]complex128, n/2+1)
			run = func() { p.RFFT(dst, x) }
		} else {
			run = func() { sink += real(fft.RFFT(x)[1]) }
		}
	case "2d":
		p := fft.NewPlanN(n, n)
		src, dst := cin(n*n), make([]complex128, n*n)
		run = func() { p.FFT(dst, src) }
	case "spec":
		x := make([]float64, n)
		for i := range x {
			x[i] = float64((i*7+1)%13) * 0.1
		}
		w := fft.Hann(256)
		run = func() { sink += fft.Spectrogram(x, 256, 128, w, 0.001)[0][0] }
	default:
		os.Exit(2)
	}
	for i := 0; i < 50; i++ {
		run()
	}
	iters := 1
	for {
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			run()
		}
		if time.Since(t0).Seconds() >= ms/3000 || iters > 1<<28 {
			break
		}
		iters *= 2
	}
	best := 1e30
	for b := 0; b < 3; b++ {
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			run()
		}
		if d := float64(time.Since(t0).Nanoseconds()) / float64(iters); d < best {
			best = d
		}
	}
	fmt.Printf("%.1f\n", best)
}
