package kernels

import "testing"

// TestStockhamPass6FMAPanicsOnL1: with the flags forced on (no AVX-512 needed:
// the panic comes before the kernel is called), a radix-6 pass of l1 < 1 panics
// rather than hand the kernel lengths it trusts.
func TestStockhamPass6FMAPanicsOnL1(t *testing.T) {
	defer func(a2, a512, z4 bool) { UseStockhamAVX2, UseStockhamAVX512, AMDZen4 = a2, a512, z4 }(UseStockhamAVX2, UseStockhamAVX512, AMDZen4)
	UseStockhamAVX2, UseStockhamAVX512, AMDZen4 = true, true, true
	defer func() {
		if recover() == nil {
			t.Error("a radix-6 pass with l1 = 0 did not panic")
		}
	}()
	buf := make([]complex128, 24)
	stockhamPass6FMA(4, 0, buf, buf, make([]complex128, skTwLen(6, 4)), false)
}
