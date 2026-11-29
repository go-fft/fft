package fft

import (
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"testing"
	"time"
)

// TestPPShare: per pass and whole-plan ns, interleaved rounds, one process.
func TestPPShare(t *testing.T) {
	if os.Getenv("PP_SHARE") == "" {
		t.Skip("PP_SHARE not set")
	}
	runtime.LockOSThread()
	for _, n := range []int{1080, 1920, 2160} {
		for _, inv := range []bool{false, true} {
			pl := NewPlan(n)
			s := pl.sk
			in := make([]complex128, n)
			out := make([]complex128, n)
			rng := rand.New(rand.NewSource(1))
			for i := range in {
				in[i] = complex(rng.Float64()-0.5, rng.Float64()-0.5)
			}
			ks := len(s.stages)
			fns := make([]func(), ks+1)
			for k := 0; k < ks; k++ {
				st := &s.stages[k]
				fns[k] = func() { st.pass(out, in, inv) }
			}
			if inv {
				fns[ks] = func() { pl.IFFT(out, in) }
			} else {
				fns[ks] = func() { pl.FFT(out, in) }
			}
			res := make([][]float64, ks+1)
			for r := 0; r < 11; r++ {
				for i, f := range fns {
					for j := 0; j < 5000; j++ {
						f()
					}
					const it = 100000
					t0 := time.Now()
					for j := 0; j < it; j++ {
						f()
					}
					res[i] = append(res[i], float64(time.Since(t0).Nanoseconds())/it)
				}
			}
			med := make([]float64, ks+1)
			for i := range res {
				sort.Float64s(res[i])
				med[i] = res[i][len(res[i])/2]
			}
			sum := 0.0
			for k := 0; k < ks; k++ {
				sum += med[k]
			}
			last := med[ks-1]
			fmt.Printf("PPSHARE n=%d inv=%v plan=%.1f sumpasses=%.1f last=%.1f S_plan=%.3f S_sum=%.3f bound=%.3f perpass=%.1f\n",
				n, inv, med[ks], sum, last, last/med[ks], last/sum, 0.27*last/med[ks], med[:ks])
		}
	}
}
