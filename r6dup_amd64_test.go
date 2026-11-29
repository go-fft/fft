//go:build amd64

package fft

// Measurement harness of the 512-bit radix-6 experiment (go-fft/fft#162,
// branch exp/r6-dup512): whole plans against v0.51.0's, FFT and IFFT, rotated
// interleaved rounds in one process; each pass of a plan alone; and the
// kernel against its Go reference.

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand"
	"os"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/go-fft/fft/internal/kernels"
)

// r6Build builds the FMA plan of n points with the factors of spec
// ("15,6,12"); a trailing "d" gives its radix-6 passes pre-duplicated
// twiddles.
func r6Build(t testing.TB, n int, spec string) *skPlan {
	dup := strings.HasSuffix(spec, "d")
	var fs []int
	for _, x := range strings.Split(strings.TrimSuffix(spec, "d"), ",") {
		v, err := strconv.Atoi(x)
		if err != nil {
			t.Fatalf("factors %q: %v", spec, err)
		}
		fs = append(fs, v)
	}
	kernels.R6DupTwiddles = dup
	defer func() { kernels.R6DupTwiddles = false }()
	return newSKPlanFactorsOpt(n, fs, true)
}

func r6Input(n int) (in, out []complex128) {
	in, out = make([]complex128, n), make([]complex128, n)
	rng := rand.New(rand.NewSource(1))
	for i := range in {
		in[i] = complex(rng.Float64()-0.5, rng.Float64()-0.5)
	}
	return
}

func r6Time(p *skPlan, out, in []complex128, inv bool, it int) float64 {
	for range it/10 + 100 {
		p.transform(out, in, inv)
	}
	t0 := time.Now()
	for range it {
		p.transform(out, in, inv)
	}
	return float64(time.Since(t0).Nanoseconds()) / float64(it)
}

func r6Env(t *testing.T, name string) string {
	v := os.Getenv(name)
	if v == "" {
		t.Skip(name + " not set")
	}
	return v
}

// TestR6Kernel: on a machine that runs the kernel, every radix-6 pass of the
// plans R6_FACTS names is bit-identical to the Go reference, and the whole
// transform agrees with the O(n²) sum.
func TestR6Kernel(t *testing.T) {
	n, _ := strconv.Atoi(r6Env(t, "R6_N"))
	for _, spec := range strings.Split(r6Env(t, "R6_FACTS"), ";") {
		p := r6Build(t, n, spec)
		in, _ := r6Input(n)
		for _, inv := range []bool{false, true} {
			ran := 0
			for k := range p.stages {
				st := &p.stages[k]
				if st.r != 6 || st.ido == 1 {
					continue
				}
				got, want := make([]complex128, n), make([]complex128, n)
				twX := st.twX
				if inv {
					twX = st.twXc
				}
				if !kernels.StockhamPassFMA(6, st.ido, st.l1, in, got, twX, inv, st.wide) {
					t.Fatalf("%s: the radix-6 kernel did not run (ido %d)", spec, st.ido)
				}
				st.passScalarFMA(want, in, st.l1, inv)
				for i := range got {
					if math.Float64bits(real(got[i])) != math.Float64bits(real(want[i])) ||
						math.Float64bits(imag(got[i])) != math.Float64bits(imag(want[i])) {
						t.Fatalf("%s inv=%v pass %d (ido %d, l1 %d): out[%d] = %v, the Go reference %v", spec, inv, k, st.ido, st.l1, i, got[i], want[i])
					}
				}
				ran++
			}
			out := make([]complex128, n)
			p.transform(out, in, inv)
			s := -1.0
			if inv {
				s = 1
			}
			var worst, norm float64
			for k := 0; k < n; k += 7 {
				var acc complex128
				for j := range in {
					acc += in[j] * cmplx.Rect(1, s*2*math.Pi*float64(j*k%n)/float64(n))
				}
				worst = math.Max(worst, cmplx.Abs(acc-out[k]))
				norm = math.Max(norm, cmplx.Abs(acc))
			}
			fmt.Printf("R6KERNEL n=%d %s inv=%v radix-6 passes bit-identical: %d, max |err|/max|X| vs direct sum %.3g\n", n, spec, inv, ran, worst/norm)
			if worst/norm > 1e-13 {
				t.Errorf("%s inv=%v: error %.3g", spec, inv, worst/norm)
			}
		}
	}
}

// TestR6Final: R6_BASE's plan against each plan of R6_FACTS.
func TestR6Final(t *testing.T) {
	n, _ := strconv.Atoi(r6Env(t, "R6_N"))
	specs := append([]string{r6Env(t, "R6_BASE")}, strings.Split(r6Env(t, "R6_FACTS"), ";")...)
	rounds, iters := 15, 20000
	if v, _ := strconv.Atoi(os.Getenv("R6_ROUNDS")); v > 0 {
		rounds = v
	}
	runtime.LockOSThread()
	in, out := r6Input(n)
	plans := make([]*skPlan, len(specs))
	for i, s := range specs {
		plans[i] = r6Build(t, n, s)
	}
	for _, inv := range []bool{false, true} {
		res := make([][]float64, len(plans))
		for r := range rounds {
			for i := range plans {
				k := (i + r) % len(plans)
				res[k] = append(res[k], r6Time(plans[k], out, in, inv, iters))
			}
		}
		med := func(i int) float64 {
			s := slices.Clone(res[i])
			sort.Float64s(s)
			return s[len(s)/2]
		}
		dir := "FFT"
		if inv {
			dir = "IFFT"
		}
		for i := range plans {
			win := 0
			for r := range res[i] {
				if res[i][r] < res[0][r] {
					win++
				}
			}
			s := slices.Clone(res[i])
			sort.Float64s(s)
			fmt.Printf("R6FINAL n=%d %-4s %-14s median %.1f ns min %.1f base/this %.3f wins %d/%d\n", n, dir, specs[i], med(i), s[0], med(0)/med(i), win, len(res[i]))
		}
	}
}

// TestR6Pass: every pass of each plan of R6_FACTS alone, best of nine.
func TestR6Pass(t *testing.T) {
	n, _ := strconv.Atoi(r6Env(t, "R6_N"))
	runtime.LockOSThread()
	in, out := r6Input(n)
	for _, spec := range strings.Split(r6Env(t, "R6_FACTS"), ";") {
		p := r6Build(t, n, spec)
		sum := 0.0
		for k := range p.stages {
			st := &p.stages[k]
			best := math.Inf(1)
			for range 9 {
				for range 5000 {
					st.pass(out, in, false)
				}
				const it = 100000
				t0 := time.Now()
				for range it {
					st.pass(out, in, false)
				}
				best = math.Min(best, float64(time.Since(t0).Nanoseconds())/it)
			}
			sum += best
			fmt.Printf("R6PASS n=%d %-12s pass %d r=%-2d ido=%-3d l1=%-3d fma=%v best %.1f ns\n", n, spec, k, st.r, st.ido, st.l1, st.fma, best)
		}
		fmt.Printf("R6PASS n=%d %-12s sum %.1f ns, whole %.1f ns\n", n, spec, sum, r6Time(p, out, in, false, 100000))
	}
}
