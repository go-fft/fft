package kernels

import "testing"

// TestStockhamPass6FMAPanicsOnL1: with the flags forced on (no AVX-512 needed:
// the panic comes before the kernel is called), a radix-6 pass of l1 < 1 panics
// rather than hand the kernel lengths it trusts.
func TestStockhamPass6FMAPanicsOnL1(t *testing.T) {
	defer func(a2, a512, z4 bool) { UseStockhamAVX2, UseStockhamAVX512, AMDZen4 = a2, a512, z4 }(UseStockhamAVX2, UseStockhamAVX512, AMDZen4)
	UseStockhamAVX2, UseStockhamAVX512, AMDZen4 = true, true, true
	defer func() {
		// The message, not just a panic: with the guard deleted, l1 = 0 still
		// panics later on cc[n-1] (index out of range), which must not pass.
		const want = "kernels: StockhamPass: ido and l1 must be at least 1"
		switch r := recover(); r {
		case nil:
			t.Error("a radix-6 pass with l1 = 0 did not panic")
		case want:
		default:
			t.Errorf("panic = %v, want the l1 guard's %q", r, want)
		}
	}()
	buf := make([]complex128, 24)
	stockhamPass6FMA(4, 0, buf, buf, make([]complex128, skTwLen(6, 4)), false)
}
