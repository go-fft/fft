package kernels

import "testing"

// forceHostSIMD runs the test with the host's AVX2 kernels on even when the
// simulated class (GOFFT_CPUSIM=generic) switched them off (ForceHostSIMD). It
// skips only on hardware that has no AVX2.
func forceHostSIMD(t *testing.T) {
	t.Helper()
	restore, ok := ForceHostSIMD()
	t.Cleanup(restore)
	if !ok {
		t.Skip("no AVX2 on this hardware: the SIMD arms are covered by the AVX2 classes")
	}
}
