package fft

import (
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// dct4PairAsmSwitch sets whether the pair forms run the AVX2 kernels and returns
// the old setting.
func dct4PairAsmSwitch(on bool) bool {
	old := dct4PairAsm
	dct4PairAsm = on
	return old
}

// forceDCT4Pair routes the pair forms to the AVX2+FMA kernels for the test even
// when the simulated class (GOFFT_CPUSIM=generic) has them off. It skips only on
// hardware without AVX2 and FMA3, where the other classes cover the kernels.
func forceDCT4Pair(t *testing.T) {
	t.Helper()
	forceHostSIMD(t)
	if !kernels.UseFMA {
		t.Skip("no FMA3 on this hardware: the pair kernels are not routed")
	}
	t.Cleanup(func(old bool) func() { return func() { dct4PairAsmSwitch(old) } }(dct4PairAsmSwitch(true)))
}
