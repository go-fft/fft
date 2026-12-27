package fft

import "testing"

// tailLengths reach every engine of Plan and Plan32: powers of two (iterative
// kernel, Stockham, the fused kernels where the CPU has them), smooth lengths
// (Stockham), primes with a smooth n-1 (Rader) and primes without (Bluestein).
var tailLengths = []int{2, 3, 4, 8, 12, 16, 23, 30, 64, 97, 101, 128, 256, 512, 1024, 1031, 2048, 4096}

const tailExtra = 5

// tailSentinel fills the dst[n:] a call must leave as it is.
const tailSentinel = complex(100, -100)

// TestEngineKeepsDstTail: every engine, given a dst and a src longer than the
// plan, writes dst[:n] only, and computes the same transform as with slices of
// exactly n points (go-fft/fft#217 pinned it at n <= 1 only). Plan must reach
// all four of its engines, Plan32 its three, or the test would pass by not
// looking.
func TestEngineKeepsDstTail(t *testing.T) {
	isolatePlans(t)
	seen := map[string]bool{}
	run := func() {
		for _, n := range tailLengths {
			p := NewPlan(n)
			switch {
			case p.it != nil:
				seen["it"] = true
			case p.sk != nil:
				seen["sk"] = true
			case p.rader != nil:
				seen["rader"] = true
			case p.bluestein != nil:
				seen["bluestein"] = true
			}
			checkPlanTail(t, p, n)
		}
	}
	run()
	// Where the iterative kernel starts depends on the platform
	// (pow2StockhamMaxDefault); route every power of two to it once more.
	old := pow2StockhamMax
	t.Cleanup(func() { pow2StockhamMax = old })
	pow2StockhamMax = 1
	run()
	for _, e := range []string{"it", "sk", "rader", "bluestein"} {
		if !seen[e] {
			t.Errorf("no length of tailLengths reached the %s engine of Plan", e)
		}
	}

	seen32 := map[string]bool{}
	for _, n := range tailLengths {
		p := NewPlan32(n)
		switch {
		case p.fs != 0:
			seen32["fused"] = true
		case p.sk != nil:
			seen32["sk"] = true
		case p.rader != nil:
			seen32["rader"] = true
		case p.bluestein != nil:
			seen32["bluestein"] = true
		}
		checkPlan32Tail(t, p, n, "")
	}
	for _, e := range []string{"sk", "rader", "bluestein"} {
		if !seen32[e] {
			t.Errorf("no length of tailLengths reached the %s engine of Plan32", e)
		}
	}
}

// TestPlan32FusedFakeKeepsDstTail: the fused branch, taken deterministically
// through the fake kernel, also writes dst[:n] only.
func TestPlan32FusedFakeKeepsDstTail(t *testing.T) {
	isolatePlans(t)
	const n = 16
	p := NewPlan32(n)
	p.fs = fusedSFake
	checkPlan32Tail(t, p, n, " (fake fused kernel)")
}

func checkPlanTail(t *testing.T, p *Plan, n int) {
	t.Helper()
	src := make([]complex128, n+tailExtra)
	for i := range src {
		src[i] = complex(float64(i%13)-6, float64(i%7)-3)
	}
	for _, inverse := range []bool{false, true} {
		want := make([]complex128, n)
		dst := make([]complex128, n+tailExtra)
		for i := range dst {
			dst[i] = tailSentinel
		}
		if inverse {
			p.IFFT(want, src[:n])
			p.IFFT(dst, src)
		} else {
			p.FFT(want, src[:n])
			p.FFT(dst, src)
		}
		for i := 0; i < n; i++ {
			if dst[i] != want[i] {
				t.Fatalf("Plan n=%d inverse=%v: dst[%d] = %v, want %v (as with n-point slices)", n, inverse, i, dst[i], want[i])
			}
		}
		for i := n; i < len(dst); i++ {
			if dst[i] != tailSentinel {
				t.Fatalf("Plan n=%d inverse=%v: dst[%d] = %v, want untouched", n, inverse, i, dst[i])
			}
		}
	}
}

func checkPlan32Tail(t *testing.T, p *Plan32, n int, what string) {
	t.Helper()
	src := make([]complex64, n+tailExtra)
	for i := range src {
		src[i] = complex(float32(i%13)-6, float32(i%7)-3)
	}
	for _, inverse := range []bool{false, true} {
		want := make([]complex64, n)
		dst := make([]complex64, n+tailExtra)
		for i := range dst {
			dst[i] = complex64(tailSentinel)
		}
		if inverse {
			p.IFFT(want, src[:n])
			p.IFFT(dst, src)
		} else {
			p.FFT(want, src[:n])
			p.FFT(dst, src)
		}
		for i := 0; i < n; i++ {
			if dst[i] != want[i] {
				t.Fatalf("Plan32 n=%d inverse=%v%s: dst[%d] = %v, want %v (as with n-point slices)", n, inverse, what, i, dst[i], want[i])
			}
		}
		for i := n; i < len(dst); i++ {
			if dst[i] != complex64(tailSentinel) {
				t.Fatalf("Plan32 n=%d inverse=%v%s: dst[%d] = %v, want untouched", n, inverse, what, i, dst[i])
			}
		}
	}
}
