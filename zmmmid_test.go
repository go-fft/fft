package fft

import (
	"fmt"
	"math"
	"testing"
)

// TestZMMMidAccuracy holds FMA plans with a radix-10 or radix-12 middle pass
// (on a Zen 4 these run on the 512-bit kernels) to the c2c accuracy bound
// against the double-double oracle, both directions.
func TestZMMMidAccuracy(t *testing.T) {
	forceFMA(t)
	for _, n := range []int{144, 288, 720, 1080, 1296, 1440, 1920, 2160, 4320} {
		p := NewPlanWith(n, Options{FMA: true})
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
				t.Logf("n=%d inverse=%v seed=%d: error ratio %.3f (bound %v)", n, inverse, seed, r, accBound["c2c"])
				if r > accBound["c2c"] || math.IsNaN(err) {
					t.Errorf("n=%d inverse=%v seed=%d: ratio %.3f above bound %v", n, inverse, seed, r, accBound["c2c"])
				}
			}
		}
	}
}

// BenchmarkZMMMidPlan is the whole default plan of the lengths with a
// radix-10 or radix-12 middle pass, and of two without (1000, 1440).
func BenchmarkZMMMidPlan(b *testing.B) {
	for _, n := range []int{1000, 1080, 1296, 1440, 1920, 2160} {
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
