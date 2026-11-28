package kernels

import (
	"math"
	"math/cmplx"
	"testing"
)

// TestRadix12ZMMMatchesAVX2 (exp/r12-zmm): the 512-bit radix-8, -10 and -12
// FMA passes give the AVX2 FMA passes' bits, signed zeros, infinities and NaN
// included, for every ido >= 4 (the multiples of four, the 2-point and 1-point
// tails and their sum) and several block counts, both directions.
func TestRadix12ZMMMatchesAVX2(t *testing.T) {
	if !supportsAVX512F() || !supportsAVX512DQ() || !supportsAVX2() || !supportsFMA() {
		t.Skip("no AVX-512F+DQ / AVX2 / FMA")
	}
	for _, r := range []int{8, 10, 12} {
		for _, ido := range []int{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 20, 21, 27, 36, 64, 67} {
			for _, l1 := range []int{1, 2, 3, 8} {
				n := r * ido * l1
				root := make([]complex128, n)
				for k := range root {
					root[k] = cmplx.Exp(complex(0, -2*math.Pi*float64(k)/float64(n)))
				}
				fwd, conj := StockhamTwiddles(r, ido, l1, root)
				for _, inverse := range []bool{false, true} {
					tw, k256, k512 := fwd, &skFwd[0][0], &sk512Fwd[0][0]
					if inverse {
						tw, k256, k512 = conj, &skInv[0][0], &sk512Inv[0][0]
					}
					cc := stridedSignal(n)
					want, got := make([]complex128, n), make([]complex128, n)
					skPass256FMA[r](&cc[0], &want[0], &tw[0], k256, ido, l1)
					skPassZMMExp[r](&cc[0], &got[0], &tw[0], k512, ido, l1)
					for i := range want {
						if !sameC(got[i], want[i]) {
							t.Fatalf("r=%d ido=%d l1=%d inverse=%v: [%d] = %v, AVX2 FMA %v", r, ido, l1, inverse, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
}
