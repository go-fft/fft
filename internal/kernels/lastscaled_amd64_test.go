package kernels

import "testing"

// TestStockhamLastScaledRefusals: a radix without a scaled kernel is refused
// without touching its arguments, and a radix-12 call with no block panics
// before the kernel runs.
func TestStockhamLastScaledRefusals(t *testing.T) {
	if StockhamLastScaled(11, 1, nil, nil, true, 0.5) {
		t.Fatal("radix 11 ran a scaled kernel")
	}
	if StockhamLastScaledOK(11) {
		t.Fatal("StockhamLastScaledOK(11) = true")
	}
	restore, ok := ForceHostSIMD()
	defer restore()
	if !ok || !StockhamLastScaledOK(12) {
		t.Skip("no scaled radix-12 kernel on this machine")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("l1 = 0 did not panic")
		}
	}()
	StockhamLastScaled(12, 0, nil, nil, true, 0.5)
}
