package fft

import (
	"math"
	"sync"
	"testing"
)

// it32TestOpts are the plain and the phased radix-4 pass (each
// architecture's default is one of them).
var it32TestOpts = []it32Opts{{}, {phased: true}}

// it32MaxExp is the largest exponent the tests run: 2^16, 2^12 under -race or
// -short.
func it32MaxExp() int {
	if raceEnabled || testing.Short() {
		return 12
	}
	return 16
}

// directDFT64 is the O(n²) DFT of x in float64, each root exp(∓2πi·(jk mod
// n)/n) computed from its exact index.
func directDFT64(x []complex64, inverse bool) []complex128 {
	n := len(x)
	s := -2 * math.Pi / float64(n)
	if inverse {
		s = -s
	}
	out := make([]complex128, n)
	for k := range out {
		var re, im float64
		for j, v := range x {
			sn, cs := math.Sincos(s * float64(j*k%n))
			re += float64(real(v))*cs - float64(imag(v))*sn
			im += float64(real(v))*sn + float64(imag(v))*cs
		}
		out[k] = complex(re, im)
	}
	return out
}

// relErr64 is ‖got − want‖₂ / ‖want‖₂.
func relErr64(got []complex64, want []complex128) float64 {
	var num, den float64
	for i, w := range want {
		d := complex128(got[i]) - w
		num += real(d)*real(d) + imag(d)*imag(d)
		den += real(w)*real(w) + imag(w)*imag(w)
	}
	return math.Sqrt(num / den)
}

// TestIT32MatchesDFT: both pass forms, every power of two from 2 to 2^16,
// forward and inverse, out of place and in place, within the c2c bound of the
// double-double oracle and, up to 1024 points, of a direct O(n²) DFT; and
// within the same bound of the Stockham passes the route replaces.
func TestIT32MatchesDFT(t *testing.T) {
	for e := 1; e <= it32MaxExp(); e++ {
		n := 1 << e
		x := toC64Slice(accComplexF64(n, uint64(e)))
		bound := fusedSBound(n)
		for _, inv := range []bool{false, true} {
			want := ddDFT(cddFromC(x), inv)
			var direct []complex128
			if n <= 1024 {
				direct = directDFT64(x, inv)
			}
			passes := make([]complex64, n)
			newSKPlan32(n).transform(passes, x, inv)
			for _, o := range it32TestOpts {
				p := newITPlan32Opts(n, o)
				for _, alias := range []bool{false, true} {
					got := make([]complex64, n)
					src := x
					if alias {
						copy(got, x)
						src = got
					}
					p.transform(got, src, inv)
					if er := errC(got, want); er > bound {
						t.Errorf("n=%d %+v inverse=%v alias=%v: %.3g above the bound %.3g", n, o, inv, alias, er, bound)
					}
					if direct != nil {
						if er := relErr64(got, direct); er > bound {
							t.Errorf("n=%d %+v inverse=%v alias=%v: %.3g from the direct DFT", n, o, inv, alias, er)
						}
					}
					if er := relErr64(got, toC128(passes)); er > bound {
						t.Errorf("n=%d %+v inverse=%v alias=%v: %.3g from the passes", n, o, inv, alias, er)
					}
				}
			}
		}
	}
}

func toC128(x []complex64) []complex128 {
	out := make([]complex128, len(x))
	for i, v := range x {
		out[i] = complex128(v)
	}
	return out
}

// TestIT32PhasedIsPlain: the phased radix-4 pass reorders the work, not the
// arithmetic: it gives the plain pass's bits, both ways.
func TestIT32PhasedIsPlain(t *testing.T) {
	for e := 1; e <= it32MaxExp(); e++ {
		n := 1 << e
		x := toC64Slice(accComplexF64(n, uint64(e)))
		for _, inv := range []bool{false, true} {
			a, b := make([]complex64, n), make([]complex64, n)
			newITPlan32Opts(n, it32Opts{}).transform(a, x, inv)
			newITPlan32Opts(n, it32Opts{phased: true}).transform(b, x, inv)
			for i := range a {
				if a[i] != b[i] {
					t.Fatalf("n=%d inverse=%v: the phased pass differs at %d", n, inv, i)
				}
			}
		}
	}
}

// TestIT32Impulses: a unit impulse at every position of 64 points gives the
// exact roots of unity within a few ulps, both ways.
func TestIT32Impulses(t *testing.T) {
	const n = 64
	for _, o := range it32TestOpts {
		p := newITPlan32Opts(n, o)
		for j := 0; j < n; j++ {
			x := make([]complex64, n)
			x[j] = 1
			for _, inv := range []bool{false, true} {
				got := make([]complex64, n)
				p.transform(got, x, inv)
				s := -1.0
				if inv {
					s = 1
				}
				for k, g := range got {
					sn, cs := math.Sincos(s * 2 * math.Pi * float64(j*k%n) / n)
					if d := math.Hypot(float64(real(g))-cs, float64(imag(g))-sn); d > 8*eps32 {
						t.Fatalf("%+v impulse %d inverse=%v: bin %d off by %.3g", o, j, inv, k, d)
					}
				}
			}
		}
	}
}

// TestIT32Route: with the route on, a public Plan32 (and FFT32, IFFT32,
// RFFT32, the ...With forms) of a power of two up to it32MaxN takes the
// in-place transform, within the error bound; other lengths, Options.Exact and
// the plans under the N-D and real-2-D transforms keep the passes; and it
// costs no allocation in steady state, in place or not. Off, no plan takes it.
func TestIT32Route(t *testing.T) {
	isolatePlans(t)
	defer func(v bool) { it32Enabled = v }(it32Enabled)
	it32Enabled = false
	if NewPlan32(1024).it != nil {
		t.Fatal("the route is off and a plan takes it")
	}
	it32Enabled = true
	forgetAllPlans()
	for _, n := range []int{2, 4, 8, 1024, 2048} {
		p := NewPlan32(n)
		if p.it == nil || p.sk != nil {
			t.Fatalf("n=%d: the plan does not take the route", n)
		}
		x := toC64Slice(accComplexF64(n, 3))
		for _, inv := range []bool{false, true} {
			got := make([]complex64, n)
			if inv {
				p.IFFTNorm(got, x, NormForward)
			} else {
				p.FFT(got, x)
			}
			if e := errC(got, ddDFT(cddFromC(x), inv)); e > fusedSBound(n) {
				t.Errorf("n=%d inverse=%v: %.3g above the bound", n, inv, e)
			}
		}
		if e := errC(FFT32(x), ddDFT(cddFromC(x), false)); e > fusedSBound(n) {
			t.Errorf("FFT32 n=%d: %.3g above the bound", n, e)
		}
		if got := IFFT32(FFT32(x)); relErr64(got, toC128(x)) > 2*fusedSBound(n) {
			t.Errorf("IFFT32(FFT32) n=%d does not return the input", n)
		}
	}
	func(old bool) { // a fused kernel that is on wins
		defer func() { fusedSEnabled[64] = old }()
		fusedSEnabled[64] = true
		if p := NewPlan32(64); p.it != nil || p.fs != 64 {
			t.Error("n=64: the in-place transform is taken over a fused kernel that is on")
		}
	}(fusedSEnabled[64])
	if NewPlan32(it32MaxN).it == nil {
		t.Errorf("n=%d (the bound) does not take the route", it32MaxN)
	}
	for _, n := range []int{0, 1, 12, 1000, 2 * it32MaxN} {
		if NewPlan32(n).it != nil {
			t.Errorf("n=%d takes the route", n)
		}
	}
	if cachedPlan32(1024).it != nil || cachedPlan32F(1024, Options{Exact: true}.fusedS32()).it != nil {
		t.Error("an internal or Exact plan takes the route")
	}
	if NewRealPlan32(2048).half.it == nil {
		t.Error("the half plan of a public RealPlan32 does not take the route")
	}
	x := toC64Slice(accComplexF64(1024, 5))
	a, b := FFT32With(x, Options{Exact: true}), make([]complex64, 1024)
	newSKPlan32(1024).transform(b, x, false)
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("FFT32With(Exact) is not the passes' bits with the route on")
		}
	}
	p := NewPlan32(256)
	dst := make([]complex64, 256)
	p.FFT(dst, x[:256])
	if n := testing.AllocsPerRun(50, func() { p.FFT(dst, x[:256]) }); n != 0 {
		t.Errorf("%v allocations per call", n)
	}
	if n := testing.AllocsPerRun(50, func() { p.FFT(dst, dst) }); n != 0 {
		t.Errorf("%v allocations per call in place", n)
	}
}

// TestIT32Concurrent: one plan shared by goroutines, each transforming its own
// buffers, in place and not, gives each the bits of a lone call (run it under
// -race).
func TestIT32Concurrent(t *testing.T) {
	const n = 4096
	p := newITPlan32(n)
	x := toC64Slice(accComplexF64(n, 7))
	want := make([]complex64, n)
	p.transform(want, x, false)
	var wg sync.WaitGroup
	errs := make(chan string, 16)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(alias bool) {
			defer wg.Done()
			for r := 0; r < 20; r++ {
				got := make([]complex64, n)
				src := x
				if alias {
					copy(got, x)
					src = got
				}
				p.transform(got, src, false)
				for i := range got {
					if got[i] != want[i] {
						errs <- "a concurrent call differs from a lone one"
						return
					}
				}
			}
		}(g%2 == 1)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Fatal(e)
	}
}
