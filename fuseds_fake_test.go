package fft

import "testing"

// TestPlan32FusedFake: when the fused branch's kernel ran, execute returns at
// once and does not run the passes behind it. The fake kernel only copies, so a
// result equal to the input proves no transform ran after it; a plan without the
// fake (fs = 0) does transform. Deterministic on every CPU and GOARCH.
func TestPlan32FusedFake(t *testing.T) {
	isolatePlans(t)
	const n = 16
	src := make([]complex64, n)
	for i := range src {
		src[i] = complex(float32(i+1), float32(-i))
	}
	p := NewPlan32(n)
	p.fs = fusedSFake
	got := p.FFT(make([]complex64, n), src)
	for i := range src {
		if got[i] != src[i] {
			t.Fatalf("index %d: %v, the fake kernel copies %v (the passes ran after it)", i, got[i], src[i])
		}
	}
	p.fs = 0
	if got := p.FFT(make([]complex64, n), src); got[0] == src[0] {
		t.Fatal("a plan without a fused kernel returned its input")
	}
}

// TestPlan32ExecuteNoAllocs holds the escape analysis of execute's fused branch:
// the kernels are direct calls (a function variable made dst and src escape,
// 36.6 ns and no allocation became 62.3 ns and one, go-fft/fft#179), with the
// fake kernel and with the route in force.
func TestPlan32ExecuteNoAllocs(t *testing.T) {
	isolatePlans(t)
	const n = 256
	src, dst := make([]complex64, n), make([]complex64, n)
	for i := range src {
		src[i] = complex(float32(i%7), 1)
	}
	p := NewPlan32(n)
	for _, fs := range []int{p.fs, fusedSFake, 0} {
		p.fs = fs
		p.FFT(dst, src) // warm the pools
		if a := testing.AllocsPerRun(50, func() { p.FFT(dst, src) }); a != 0 {
			t.Errorf("fs=%d: %v allocs per call, want 0", fs, a)
		}
		if a := testing.AllocsPerRun(50, func() { p.FFT(dst, dst) }); a != 0 {
			t.Errorf("fs=%d in place: %v allocs per call, want 0", fs, a)
		}
	}
}
