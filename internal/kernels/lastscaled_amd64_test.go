package kernels

import (
	"math"
	"testing"
)

// TestStockhamLastScaledRefusals: a radix without a scaled kernel is refused
// without touching its arguments, and a call with no block panics before the
// kernel runs.
func TestStockhamLastScaledRefusals(t *testing.T) {
	restore, ok := ForceHostSIMD()
	defer restore()
	refused := func(radices ...int) {
		t.Helper()
		for _, r := range radices {
			for _, fused := range []bool{false, true} {
				if StockhamLastScaled(r, 1, nil, nil, true, fused, 0.5) || StockhamLastScaledOK(r) {
					t.Fatalf("radix %d, fused %v: a scaled kernel", r, fused)
				}
			}
		}
	}
	refused(-1, 8, 11, 21)
	// Without the AVX2 kernels, and for radix 12 once it has a fused final
	// pass of its own, nothing runs.
	func() {
		on, twin := UseStockhamAVX2, skLast256FMA[12]
		defer func() { UseStockhamAVX2, skLast256FMA[12] = on, twin }()
		UseStockhamAVX2 = false
		refused(12, 16)
		UseStockhamAVX2, skLast256FMA[12] = on, skLast256FMA[16]
		refused(12)
	}()
	if !ok || !StockhamLastScaledOK(12) {
		t.Skip("no scaled kernels on this machine")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("l1 = 0 did not panic")
		}
	}()
	StockhamLastScaled(12, 0, nil, nil, true, false, 0.5)
}

// TestStockhamLastScaledBits: each scaled kernel stores the bits of the final
// pass it replaces followed by one product per part, for an odd and an even
// number of blocks, fused and not.
func TestStockhamLastScaledBits(t *testing.T) {
	restore, ok := ForceHostSIMD()
	defer restore()
	if !ok {
		t.Skip("no SIMD kernels on this machine")
	}
	for _, r := range []int{12, 16} {
		for _, fused := range []bool{false, true} {
			if fused && !UseFMA {
				continue
			}
			for _, l1 := range []int{1, 2, 3, 64} {
				n := r * l1
				src := make([]complex128, n)
				for i := range src {
					src[i] = complex(math.Sin(float64(i)+0.3), math.Cos(float64(3*i)))
				}
				want, got := make([]complex128, n), make([]complex128, n)
				pass := StockhamPass
				if fused {
					pass = StockhamPassFMA
				}
				if !pass(r, 1, l1, src, want, nil, true, false) {
					t.Fatalf("radix %d: no unscaled pass", r)
				}
				s := 1 / float64(n)
				for i, v := range want {
					want[i] = complex(real(v)*s, imag(v)*s)
				}
				if !StockhamLastScaled(r, l1, src, got, true, fused, s) {
					t.Fatalf("radix %d fused %v: no scaled pass", r, fused)
				}
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("radix %d fused %v l1 %d: element %d = %v, want %v", r, fused, l1, i, got[i], want[i])
					}
				}
			}
		}
	}
}
