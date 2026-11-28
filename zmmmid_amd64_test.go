package fft

import (
	"fmt"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// zmmMidPasses lists the twiddled radix-10 and radix-12 passes (ido >= 4, on
// the interleaved layout) of n's FMA plan: the passes kernels.StockhamPassFMA
// runs on the 512-bit kernels on a Zen 4.
func zmmMidPasses(n int) [][2]int {
	var out [][2]int
	if p := NewPlanWith(n, Options{FMA: true}); p.sk != nil {
		for _, st := range p.sk.stages {
			if (st.r == 10 || st.r == 12) && st.ido >= 4 && st.split == 0 {
				out = append(out, [2]int{st.r, st.ido})
			}
		}
	}
	return out
}

// TestZMMMidPlans pins which lengths have a pass the Zen 4's 512-bit radix-10
// and -12 kernels take: 1080 (radix 10), 1920 and 2160 (radix 12), and none
// of 1000 and 1440, whose plans are r5/r8 and r3/r8/r20 passes. The plans
// depend on the CPU's routing tables, so it asserts on a Zen 4 only; the
// kernel choice itself is tested in internal/kernels on any machine.
func TestZMMMidPlans(t *testing.T) {
	if !kernels.AMDZen4 {
		t.Skip("the plan shapes below are the Zen 4's")
	}
	forceFMA(t)
	for n, want := range map[int][][2]int{
		1080: {{10, 12}},
		1920: {{12, 20}},
		2160: {{12, 12}},
		1000: nil,
		1440: nil,
	} {
		got := zmmMidPasses(n)
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("n=%d: radix-10/12 middle passes %v, want %v", n, got, want)
		}
	}
}
