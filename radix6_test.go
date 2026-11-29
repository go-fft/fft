package fft

import (
	"fmt"
	"math"
	"testing"
)

// TestRadix6FMAPlans holds FMA plans with a fused radix-6 pass (first, middle
// and last: 15·6·12 is the Zen 4's plan of 1080) to the c2c accuracy bound
// against the double-double oracle, both directions, on every architecture:
// the pass is the Go one (bfly6FMA) wherever the 512-bit kernel is absent.
func TestRadix6FMAPlans(t *testing.T) {
	for _, f := range [][]int{{15, 6, 12}, {6, 15, 12}, {5, 6, 6}, {6, 6}} {
		n := 1
		for _, r := range f {
			n *= r
		}
		p := &Plan{n: n, sk: newSKPlanFactorsOpt(n, f, true)}
		fused := 0
		for _, st := range p.sk.stages {
			if st.r == 6 && st.fma {
				fused++
			}
		}
		if fused == 0 {
			t.Fatalf("factors %v: no fused radix-6 pass", f)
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
				if r := accRatio(err, n, eps64); r > accBound["c2c"] || math.IsNaN(err) {
					t.Errorf("factors %v inverse=%v seed=%d: ratio %.3f above bound %v", f, inverse, seed, r, accBound["c2c"])
				}
			}
		}
	}
}
