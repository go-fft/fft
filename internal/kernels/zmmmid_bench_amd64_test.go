package kernels

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"
)

// BenchmarkZMMMidPass times one twiddled radix-10 or -12 pass of the plans it
// speeds up (1080: radix 10, ido 12; 1920: radix 12, ido 20; 2160: radix 12,
// ido 12), the AVX2 FMA kernel against its 512-bit twin, on the same data.
// Compare the variants with `benchstat -col /impl`, one fresh process per
// run. Skipped where AVX-512 is not available.
func BenchmarkZMMMidPass(b *testing.B) {
	if !supportsAVX512F() || !supportsAVX512DQ() || !supportsAVX2() || !supportsFMA() {
		b.Skip("no AVX-512F+DQ / AVX2 / FMA")
	}
	for _, s := range [][3]int{{10, 12, 9}, {12, 20, 8}, {12, 12, 15},
		{9, 120, 1}, {9, 40, 3}, {9, 12, 10}, {15, 12, 12}, {15, 144, 1}, {15, 8, 9}, {15, 72, 1}, {20, 8, 12}, {20, 12, 8}, {20, 96, 1}, {20, 24, 4}} {
		r, ido, l1 := s[0], s[1], s[2]
		n := r * ido * l1
		root := make([]complex128, n)
		for k := range root {
			root[k] = cmplx.Exp(complex(0, -2*math.Pi*float64(k)/float64(n)))
		}
		tw, _ := StockhamTwiddles(r, ido, l1, root)
		cc, ch := stridedSignal(n), make([]complex128, n)
		for _, impl := range []string{"avx2", "zmm"} {
			b.Run(fmt.Sprintf("r%d_ido%d_l1_%d/impl=%s", r, ido, l1, impl), func(b *testing.B) {
				fn, k := skPass256FMA[r], &skFwd[0][0]
				if impl == "zmm" {
					fn, k = skPassZMMMid[r], &sk512Fwd[0][0]
				}
				for i := 0; i < b.N; i++ {
					fn(&cc[0], &ch[0], &tw[0], k, ido, l1)
				}
			})
		}
	}
}
