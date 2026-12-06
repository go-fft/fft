package fft

import (
	"fmt"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// zmmMidPasses lists the twiddled radix-10, -12, -15 and -20 passes (ido >= 4, on
// the interleaved layout) of n's FMA plan: the passes kernels.StockhamPassFMA
// runs on the 512-bit kernels on a Zen 4.
func zmmMidPasses(n int) [][2]int {
	var out [][2]int
	if p := NewPlanWith(n, Options{FMA: true}); p.sk != nil {
		for _, st := range p.sk.stages {
			if (st.r == 6 || st.r == 10 || st.r == 12 || st.r == 15 || st.r == 20) && st.ido >= 4 && st.split == 0 && st.fma {
				out = append(out, [2]int{st.r, st.ido})
			}
		}
	}
	return out
}

// TestZMMMidRealPlans runs real default-FMA plans, both directions, and asserts
// through the kernels' interposer that the 512-bit radix-10/-12/-15/-20 kernel runs on
// the real path exactly for the passes above, with their (radix, ido, l1), and
// not at all for 1000. It needs a Zen 4 with AVX-512 (the CI runners
// have none of them, so it is skipped there; the choice itself is covered by
// TestZMMMidRouting with recorders).
func TestZMMMidRealPlans(t *testing.T) {
	if !kernels.AMDZen4 || !kernels.UseStockhamAVX512 {
		t.Skip("needs a Zen 4 with AVX-512")
	}
	forceFMA(t)
	var got [][3]int
	defer kernels.InterposeZMMMid(func(r, ido, l1 int) { got = append(got, [3]int{r, ido, l1}) })()
	for n, want := range map[int][][3]int{
		1080: {{15, 72, 1}, {6, 12, 15}},
		1920: {{12, 160, 1}, {20, 8, 12}},
		2160: {{15, 144, 1}, {12, 12, 15}},
		1000: nil,
		1440: {{12, 120, 1}, {10, 12, 12}},
		1296: {{6, 216, 1}, {6, 36, 6}},
	} {
		p := NewPlanWith(n, Options{FMA: true})
		x := accComplexF64(n, 1)
		dst := make([]complex128, n)
		for _, inverse := range []bool{false, true} {
			got = nil
			if inverse {
				p.IFFT(dst, x)
			} else {
				p.FFT(dst, x)
			}
			if fmt.Sprint(got) != fmt.Sprint(want) {
				t.Errorf("n=%d inverse=%v: 512-bit kernels ran %v, want %v", n, inverse, got, want)
			}
		}
	}
}

// TestZMMMidPlans pins which lengths have a pass the Zen 4's 512-bit radix-10,
// -12, -15 and -20 kernels take: 1080 (radix 15 then 6), 1920 (radix 12 then 20), 2160
// (radix 15 then 12), 1440 (radix 12 then 10, zen4Zmm512FMATable), 1296 (radix 6 twice, same table), and none of 1000, whose plan is r5/r8. The plans
// depend on the CPU's routing tables, so it asserts on a Zen 4 only; the
// kernel choice itself is tested in internal/kernels on any machine.
func TestZMMMidPlans(t *testing.T) {
	if !kernels.AMDZen4 {
		t.Skip("the plan shapes below are the Zen 4's")
	}
	forceFMA(t)
	for n, want := range map[int][][2]int{
		1080: {{15, 72}, {6, 12}},
		1920: {{12, 160}, {20, 8}},
		2160: {{15, 144}, {12, 12}},
		1000: nil,
		1440: {{12, 120}, {10, 12}},
		1296: {{6, 216}, {6, 36}},
	} {
		got := zmmMidPasses(n)
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("n=%d: radix-10/12/15/20 middle passes %v, want %v", n, got, want)
		}
	}
}
