package fft

// Measurement-only (branch exp/plan-reorder): public-API timings of a mixed
// list of lengths in one process, in the order given, PR_ROUNDS rounds.

import (
	"fmt"
	"os"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

func prTimeFn(f func(), it int) float64 {
	for j := 0; j < it/10+100; j++ {
		f()
	}
	t0 := time.Now()
	for j := 0; j < it; j++ {
		f()
	}
	return float64(time.Since(t0).Nanoseconds()) / float64(it)
}

func TestPRAPI(t *testing.T) {
	order := os.Getenv("PR_ORDER")
	if order == "" {
		t.Skip("PR_ORDER not set")
	}
	rounds, _ := strconv.Atoi(os.Getenv("PR_ROUNDS"))
	if rounds == 0 {
		rounds = 9
	}
	runtime.LockOSThread()
	var ns []int
	for _, x := range strings.Split(order, ",") {
		v, _ := strconv.Atoi(x)
		ns = append(ns, v)
	}
	type key struct {
		n   int
		inv bool
	}
	res := map[key][]float64{}
	plans := map[int]*Plan{}
	for _, n := range ns {
		plans[n] = NewPlan(n)
	}
	for r := 0; r < rounds; r++ {
		for _, n := range ns {
			in, out := prInput(n)
			p := plans[n]
			for _, inv := range []bool{false, true} {
				f := func(it int) float64 {
					return prTimeFn(func() {
						if inv {
							p.IFFT(out, in)
						} else {
							p.FFT(out, in)
						}
					}, it)
				}
				res[key{n, inv}] = append(res[key{n, inv}], f(20000))
			}
		}
	}
	for _, n := range ns {
		for _, inv := range []bool{false, true} {
			s := slices.Clone(res[key{n, inv}])
			sort.Float64s(s)
			fmt.Printf("PRAPI n=%d inv=%v median %.1f min %.1f\n", n, inv, s[len(s)/2], s[0])
		}
	}
}
