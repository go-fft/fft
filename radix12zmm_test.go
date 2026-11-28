package fft

import (
	"fmt"
	"math"
	"testing"
)

// TestRadix12ZMMAccuracy (exp/r12-zmm) holds FMA plans whose Stockham plan has
// a radix-12 middle pass (ido >= 4) to the c2c accuracy bound against the
// double-double oracle, both directions. Run it with GOFFT_R12ZMM=1 to route
// that pass to the 512-bit prototype kernel (and without, as the control).
func TestRadix12ZMMAccuracy(t *testing.T) {
	forceFMA(t)
	for _, n := range []int{144, 288, 720, 1080, 1440, 1920, 2160, 4320} {
		p := NewPlanWith(n, Options{FMA: true})
		mid := false
		if p.sk != nil {
			for _, st := range p.sk.stages {
				if st.r == 12 && st.ido >= 4 && st.l1 > 1 {
					mid = true
				}
			}
		}
		if !mid {
			t.Logf("n=%d: plan has no radix-12 middle pass (ido>=4), still checked", n)
		}
		for _, inverse := range []bool{false, true} {
			for _, seed := range []uint64{1, 2} {
				x := accComplexF64(n, seed)
				want := oracleMemo(fmt.Sprintf("c2c/%v/%d/%d", inverse, n, seed), func() []cdd {
					return oFFTN(cddFromC(x), []int{n}, []int{0}, inverse)
				})
				dst := make([]complex128, n)
				if inverse {
					p.IFFT(dst, x)
				} else {
					p.FFT(dst, x)
				}
				err := errC(dst, want)
				r := accRatio(err, n, eps64)
				t.Logf("n=%d inverse=%v seed=%d mid12=%v: err/(eps*log2n) = %.3f", n, inverse, seed, mid, r)
				if r > accBound["c2c"] || math.IsNaN(err) {
					t.Errorf("n=%d inverse=%v seed=%d: ratio %.3f above bound %v", n, inverse, seed, r, accBound["c2c"])
				}
			}
		}
	}
}

// BenchmarkR12Plan (exp/r12-zmm) is the whole default plan, for A/B runs of
// GOFFT_R12ZMM unset against =1 in fresh processes (ppdrv/r12cmp -whole).
func BenchmarkR12Plan(b *testing.B) {
	for _, n := range []int{1000, 1080, 1440, 1920, 2160} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			p := NewPlan(n)
			in := accComplexF64(n, 1)
			out := make([]complex128, n)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				p.FFT(out, in)
			}
		})
	}
}
