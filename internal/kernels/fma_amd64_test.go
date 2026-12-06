package kernels

import (
	"reflect"
	"strings"
	"testing"
)

// TestFMAEntryPointsRefuse: the FMA entry points check what their default
// counterparts check, panic with the same messages, and report false when
// the AVX2 kernels are off. No kernel runs here, so it holds on any amd64 CPU.
func TestFMAEntryPointsRefuse(t *testing.T) {
	c := make([]complex128, 64)
	// StockhamPassFMA, like StockhamPass, reports false and does nothing when
	// the AVX2 kernels are off, before it looks at its arguments; so the panic
	// checks run with them on (no kernel runs: every call below panics or
	// refuses first). Under the simulated generic class they are off.
	defer func(a bool) { UseStockhamAVX2 = a }(UseStockhamAVX2)
	UseStockhamAVX2 = true
	panics := func(name, want string, f func()) {
		t.Helper()
		defer func() {
			if r, _ := recover().(string); !strings.Contains(r, want) {
				t.Errorf("%s: panic %q, want %q", name, r, want)
			}
		}()
		f()
	}
	panics("StockhamPassFMA", "ido and l1 must be at least 1", func() { StockhamPassFMA(4, 4, 0, c, c, c, false, false) })
	panics("StockhamPassLayoutFMA", "no split kernel", func() { StockhamPassLayoutFMA(splitOut, 4, 3, 1, c, c, c, false, false) })
	panics("StockhamBatchPassFMA", "need w >= 1", func() { StockhamBatchPassFMA(4, 4, 1, c, c, c, 0, 1, 1, false) })
	panics("StockhamStridedFMA", "strides must be >= 0", func() { StockhamStridedFMA(4, c, c, c, 4, 1, -1, 16, 4, 16, 0, true, true, false, false) })
	panics("StockhamLastRunFMA", "os and gap must be >= 0", func() { StockhamLastRunFMA(4, c, c, -1, 1, 4, 4, false, false) })
	if StockhamBatchPassFMA(7, 2, 1, c, c, c, 1, 1, 1, false) || StockhamStridedFMA(8, c, c, c, 3, 1, 4, 16, 4, 16, 0, true, true, false, false) ||
		StockhamLastRunFMA(8, c, c, 4, 1, 3, 4, false, false) {
		t.Error("an FMA entry point ran a shape it has no kernel for")
	}
	UseStockhamAVX2 = false
	if StockhamPassFMA(4, 4, 1, c, c, c, false, false) || StockhamPassLayoutFMA(splitNone, 4, 4, 1, c, c, c, false, false) ||
		StockhamStridedFMA(4, c, c, c, 4, 1, 4, 16, 4, 16, 0, true, true, false, false) || StockhamLastRunFMA(4, c, c, 4, 1, 4, 4, false, false) {
		t.Error("an FMA entry point ran with the AVX2 kernels off")
	}
}

// TestFMAEntryPointsRun: with the host's SIMD forced on (the generic class
// switches it off), each FMA entry point runs a kernel on a shape that has one
// and reports true. Zero data: the kernels' results are held by the plan tests;
// this holds that the wrappers dispatch.
func TestFMAEntryPointsRun(t *testing.T) {
	forceHostSIMD(t)
	if !UseFMA {
		t.Skip("no FMA3 on this hardware: the FMA classes cover these entry points")
	}
	c := make([]complex128, 256)
	d := make([]complex128, 256)
	if !StockhamPassFMA(4, 1, 4, c, d, nil, false, false) {
		t.Error("StockhamPassFMA, ido 1: no kernel")
	}
	if !StockhamPassLayoutFMA(splitOut, 4, 4, 1, c, d, c, false, false) {
		t.Error("StockhamPassLayoutFMA: no kernel")
	}
	if !UseStockhamBatchAVX2 {
		t.Skip("no batched kernels on this hardware")
	}
	for _, inverse := range []bool{false, true} {
		if !StockhamBatchPassFMA(4, 2, 1, c, d, c, 2, 2, 2, inverse) {
			t.Error("StockhamBatchPassFMA: no kernel")
		}
	}
	if !StockhamStridedFMA(4, c, d, c, 4, 1, 4, 16, 4, 16, 0, true, true, false, false) {
		t.Error("StockhamStridedFMA: no kernel")
	}
	if !StockhamLastRunFMA(4, c, d, 4, 1, 4, 4, false, false) {
		t.Error("StockhamLastRunFMA: no kernel")
	}
}

// TestZnSelectorsFMA: the Zn selectors read the FMA half of the entry-point
// table when asked for FMA kernels, whatever the host or simulated class.
func TestZnSelectorsFMA(t *testing.T) {
	if a, _, _ := znPass(8, 2, 0, false, false, true); a != znAddrs[znFMAAt+8] {
		t.Errorf("znPass FMA: %#x", a)
	}
	if a, _ := znLast(8, false, false, true); a != znAddrs[znFMAAt+21+8] {
		t.Errorf("znLast FMA: %#x", a)
	}
}

// TestFMAKernelSelection: the selectors return the FMA twins at both widths,
// and the default final-pass kernels where a radix has no twin.
func TestFMAKernelSelection(t *testing.T) {
	same := func(a, b any) bool { return reflect.ValueOf(a).Pointer() == reflect.ValueOf(b).Pointer() }
	if !same(stockhamPassFMAKernel(8, 512), skPass8AVX512FMA) || !same(stockhamPassFMAKernel(8, 256), skPass8AVX2FMA) {
		t.Error("stockhamPassFMAKernel")
	}
	if !same(stockhamLastFMAKernel(8, 512), skLast8AVX512FMA) || !same(stockhamLastFMAKernel(16, 256), skLast16AVX2FMA) ||
		!same(stockhamLastFMAKernel(4, 512), skLast4AVX512) || !same(stockhamLastFMAKernel(5, 256), skLast5AVX2) {
		t.Error("stockhamLastFMAKernel")
	}
	if !same(stockhamLastRunFMAKernel(8, 512), skLastRun8AVX512FMA) || !same(stockhamLastRunFMAKernel(8, 256), skLastRun8AVX2FMA) ||
		!same(stockhamLastRunFMAKernel(4, 256), skLastRun4AVX2) {
		t.Error("stockhamLastRunFMAKernel")
	}
	if !same(stockhamStridedFMAKernel(8, 512), skStrided8AVX512FMA) || !same(stockhamStridedFMAKernel(4, 256), skStrided4AVX2FMA) {
		t.Error("stockhamStridedFMAKernel")
	}
	b := uint8(intelSplit512Base)
	if !same(intelSplitKernelFMA(b+splitBoth, 8, 8, 1, true), intelSplit512R8SSInvFMA) || !same(intelSplitKernelFMA(b+splitOut, 4, 8, 1, false), intelSplit512R4ISFwdFMA) ||
		!same(intelSplitKernelFMA(splitIn, 8, 4, 1, true), skSplit8SIInvFMA) || !same(intelSplitKernelFMA(splitNone, 3, 4, 1, false), skSplit3IIFwdFMA) {
		t.Error("intelSplitKernelFMA")
	}
	// Radix 32 (Round 42): the in-frame kernels from l1·ido = 64.
	if !same(intelSplitKernelFMA(splitOut, 32, 32, 1, false), skSplit32ISFwdFMA) || !same(intelSplitKernelFMA(splitOut, 32, 64, 1, false), skSplit32ISFwdFMAF) ||
		!same(intelSplitKernelFMA(b+splitIn, 32, 8, 4, true), intelSplit512R32SIInvFMA) || !same(intelSplitKernelFMA(b+splitNone, 32, 8, 8, true), intelSplit512R32IIInvFMAF) {
		t.Error("intelSplitKernelFMA, radix 32")
	}
	for _, c := range []struct {
		wide, inverse bool
		k             *float64
		fn            skLastFn
	}{
		{false, false, &skFwd[0][0], skLast32AVX2FMA}, {false, true, &skInv[0][0], skLast32AVX2FMA},
		{true, false, &sk512Fwd[0][0], skLast32AVX512FMA}, {true, true, &sk512Inv[0][0], skLast32AVX512FMA},
	} {
		if k, fn := r32LastKernel(c.wide, c.inverse); k != c.k || !same(fn, c.fn) {
			t.Errorf("r32LastKernel(%v, %v)", c.wide, c.inverse)
		}
	}
}
