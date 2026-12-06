package fft

import (
	"runtime"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// forceHostSIMD runs the test with the host's AVX2 kernels on even when the
// simulated class (GOFFT_CPUSIM=generic) switched them off: the wrappers' SIMD
// arms are reachable only with those gates on. It skips only on hardware that
// has no AVX2, where the AVX2 classes cover the arms.
func forceHostSIMD(t *testing.T) {
	t.Helper()
	isolatePlans(t)
	restore, ok := kernels.ForceHostSIMD()
	t.Cleanup(restore)
	// Without AVX2 a power of two never reaches the Stockham engine, so a plan
	// would have no sk: the length bound follows the forced gate.
	m := pow2StockhamMax
	t.Cleanup(func() { pow2StockhamMax = m })
	pow2StockhamMax = pow2StockhamMaxDefault()
	if !ok {
		t.Skip("no AVX2 on this hardware: the SIMD arms are covered by the AVX2 classes")
	}
}

// forceStripAxes is forceHostSIMD plus the init-bound strip-axis switches, which
// the simulated generic class leaves off.
func forceStripAxes(t *testing.T) {
	t.Helper()
	s, s32 := stripAxes, stripAxes32
	// Forcing the switches is meaningful only where the strip-axis engine
	// exists: amd64 (the classes switch it off at init). Elsewhere a false
	// switch means no such plans, and the amd64 classes cover the path.
	if runtime.GOARCH != "amd64" && !s {
		t.Skipf("GOARCH=%s has no strip-axis plans: the amd64 classes cover this path", runtime.GOARCH)
	}
	forceHostSIMD(t)
	t.Cleanup(func() { stripAxes, stripAxes32 = s, s32 })
	stripAxes, stripAxes32 = true, true
}
