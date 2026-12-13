package fft

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// foldInput is a reproducible input with values of mixed signs and scales.
func foldInput(n int, seed uint64) []complex128 {
	r := rand.New(rand.NewPCG(seed, 0x1f))
	x := make([]complex128, n)
	for i := range x {
		x[i] = complex(r.NormFloat64()*math.Exp2(float64(r.IntN(9)-4)), r.NormFloat64())
	}
	return x
}

// TestIFFTFoldBits: the folded inverse of a default plan is bit-identical to
// the transform followed by the standalone scaling pass it replaces, in place
// and out of place, so the fold moves no ulp (the #121 bound holds as it did).
// needFold skips unless the host can run the scaled final-pass kernel. It turns
// the AVX2 gates on as the hardware says even under a simulated class that has
// them off (the "generic" lane), so the fold is covered in every lane.
func needFold(t *testing.T) {
	t.Helper()
	restore, ok := kernels.ForceHostSIMD()
	t.Cleanup(restore)
	if !ok || !kernels.StockhamLastScaledOK(12) {
		t.Skip("no scaled final-pass kernel on this machine")
	}
	// The route the AMD AVX2 classes take (odd radices first, composite
	// factorization), so 1,296 ends in a radix-12 pass in every lane.
	oo, oc, c2, hc, he, r16, r9 := oddRadicesFirst, compOddFirst, comp2On, hswCompOn, hswE11On, compRadix16On, csRadix9On
	oddRadicesFirst, compOddFirst, comp2On = true, true, true
	hswCompOn, hswE11On, compRadix16On, csRadix9On = false, false, false, false
	t.Cleanup(func() {
		oddRadicesFirst, compOddFirst, comp2On, hswCompOn, hswE11On, compRadix16On, csRadix9On = oo, oc, c2, hc, he, r16, r9
	})
	isolatePlans(t)
}

func TestIFFTFoldBits(t *testing.T) {
	needFold(t)
	folded := 0
	for _, n := range []int{12, 24, 36, 72, 144, 288, 432, 540, 864, 972, 1296, 1728, 2592, 3888, 12 * 101} {
		for _, a := range []arith{arithDefault, arithFMA} {
			folded += foldBitsOne(t, n, a)
		}
	}
	if folded == 0 {
		t.Fatal("no size took the fold")
	}
}

// foldBitsOne checks one plan and returns 1 if it was foldable.
func foldBitsOne(t *testing.T, n int, a arith) int {
	t.Helper()
	{
		p := newPlanA(n, a)
		if p.sk == nil || !p.sk.foldable() {
			return 0
		}
		src := foldInput(n, uint64(n))
		want := make([]complex128, n)
		p.execute(want, src, true)
		scaleComplexA(want, 1/float64(n), p.ar)

		got := make([]complex128, n)
		if !p.ifftFolded(got, src) {
			t.Fatalf("n=%d arith %d: foldable plan did not fold", n, a)
		}
		for i := range want {
			if math.Float64bits(real(got[i])) != math.Float64bits(real(want[i])) || math.Float64bits(imag(got[i])) != math.Float64bits(imag(want[i])) {
				t.Fatalf("n=%d arith %d out of place: element %d = %v, want %v", n, a, i, got[i], want[i])
			}
		}
		// Through the public method, in place.
		in := append([]complex128(nil), src...)
		p.IFFT(in, in)
		for i := range want {
			if in[i] != want[i] {
				t.Fatalf("n=%d arith %d in place: element %d = %v, want %v", n, a, i, in[i], want[i])
			}
		}
	}
	return 1
}

// TestIFFTProductionFolds: no forcing. On the AMD AVX2 production route (no
// AVX-512 kernels, Intel's routes off) the default plan of 1,296 points, the
// FMA plan and the package-level IFFT all return through the fold.
func TestIFFTProductionFolds(t *testing.T) {
	isolatePlans(t)
	if !kernels.UseStockhamAVX2 || kernels.UseStockhamAVX512 || kernels.IntelCPU || !kernels.StockhamLastScaledOK(12) {
		t.Skip("not the AMD AVX2 production route")
	}
	const n = 1296
	src := foldInput(n, 11)
	dst := make([]complex128, n)
	cases := []struct {
		name string
		run  func()
		want int64
	}{
		{"NewPlan", func() { NewPlan(n).IFFT(dst, src) }, 1},
		{"FMA", func() { NewPlanWith(n, Options{FMA: true}).IFFT(dst, src) }, 1},
		{"package", func() { _ = IFFT(src) }, 1},
		{"in place", func() { x := append([]complex128(nil), src...); NewPlan(n).IFFT(x, x) }, 1},
		{"Exact", func() { NewPlanWith(n, Options{Exact: true}).IFFT(dst, src) }, 0},
	}
	for _, c := range cases {
		before := ifftFolds.Load()
		c.run()
		if got := ifftFolds.Load() - before; got != c.want {
			t.Errorf("%s: fold taken %d times, want %d", c.name, got, c.want)
		}
	}
}

// TestIFFTFoldInPlaceOdd covers the in-place path of runFolded for plans with
// an odd number of stages. It does NOT pin the ping-pong swap: mutating the
// swap does not fail it, because that mutant is equivalent (pass 0 has l1 = 1,
// so the first pass writes every element it reads at the same index and the
// result does not depend on which buffer holds the intermediate). What the test
// does assert is that the in-place folded result is bit-identical to the
// unfolded transform followed by the separate 1/n pass.
func TestIFFTFoldInPlaceOdd(t *testing.T) {
	needFold(t)
	odd := 0
	for _, n := range []int{1296, 2592, 540, 972, 36, 432} {
		p := newPlanA(n, arithDefault)
		if p.sk == nil || !p.sk.foldable() || len(p.sk.stages)%2 == 0 {
			continue
		}
		odd++
		src := foldInput(n, uint64(n)+5)
		want := make([]complex128, n)
		p.execute(want, src, true)
		scaleComplexA(want, 1/float64(n), p.ar)
		x := append([]complex128(nil), src...)
		before := ifftFolds.Load()
		p.IFFT(x, x)
		if ifftFolds.Load() != before+1 {
			t.Fatalf("n=%d: no fold", n)
		}
		for i := range want {
			if x[i] != want[i] {
				t.Fatalf("n=%d in place, %d stages: element %d = %v, want %v", n, len(p.sk.stages), i, x[i], want[i])
			}
		}
	}
	if odd == 0 {
		t.Fatal("no foldable plan with an odd number of stages")
	}
}

// TestIFFTFoldRoute pins which plans fold: 1296 (3·3·3·4·12 on the AMD AVX2
// route) does, for the default and the FMA plan; the exact and unfused plans
// never do.
func TestIFFTFoldRoute(t *testing.T) {
	needFold(t)
	src := foldInput(1296, 1)
	dst := make([]complex128, 1296)
	for _, a := range []arith{arithDefault, arithFMA} {
		if p := newPlanA(1296, a); !p.ifftFolded(dst, src) {
			t.Fatalf("1296 with arith %d did not fold", a)
		}
	}
	for _, a := range []arith{arithExact, arithPlain} {
		if p := newPlanA(1296, a); p.ifftFolded(dst, src) {
			t.Fatalf("arith %d folded", a)
		}
	}
}

// TestIFFTUsesFold: Plan.IFFT itself returns through the fold on the default
// 1296 plan, and through the separate pass on the exact one.
func TestIFFTUsesFold(t *testing.T) {
	needFold(t)
	isolatePlans(t)
	before := ifftFolds.Load()
	src := foldInput(1296, 3)
	dst := make([]complex128, 1296)
	newPlanA(1296, arithDefault).IFFT(dst, src)
	if got := ifftFolds.Load() - before; got != 1 {
		t.Fatalf("default plan: fold taken %d times, want 1", got)
	}
	newPlanA(1296, arithFMA).IFFT(dst, src)
	if got := ifftFolds.Load() - before; got != 2 {
		t.Fatalf("FMA plan: fold count %d, want 2", got)
	}
	newPlanA(1296, arithExact).IFFT(dst, src)
	if got := ifftFolds.Load() - before; got != 2 {
		t.Fatalf("exact plan: fold taken, count %d", got)
	}
}

// TestIFFTFoldRefusals: every condition that keeps a plan off the fold, one at a
// time, on a plan that would otherwise take it (ifftFolded is asked directly, so
// no transform runs with a mismatched flag).
func TestIFFTFoldRefusals(t *testing.T) {
	needFold(t)
	src := foldInput(1296, 2)
	dst := make([]complex128, 1296)
	for name, mut := range map[string]func(p *Plan){
		"f64":    func(p *Plan) { p.f64 = true },
		"f128":   func(p *Plan) { p.f128 = true },
		"f256":   func(p *Plan) { p.f256 = true },
		"f512":   func(p *Plan) { p.f512 = true },
		"f1024":  func(p *Plan) { p.f1024 = true },
		"f2048":  func(p *Plan) { p.f2048 = true },
		"cascT":  func(p *Plan) { p.sk.cascT = 1 },
		"zn":     func(p *Plan) { p.sk.zn = &kernels.ZnPlan{} },
		"split":  func(p *Plan) { p.sk.stages[len(p.sk.stages)-1].split = 1 },
		"ido":    func(p *Plan) { p.sk.stages[len(p.sk.stages)-1].ido = 2 },
		"radix":  func(p *Plan) { p.sk.stages[len(p.sk.stages)-1].r = 8 },
		"nostgs": func(p *Plan) { p.sk.stages = nil },
		"nosk":   func(p *Plan) { p.sk = nil },
		"n1":     func(p *Plan) { p.n = 1 },
		"n0":     func(p *Plan) { p.n = 0 },
	} {
		p := newPlanA(1296, arithFMA)
		mut(p)
		if foldedNoPanic(t, name, p, dst, src) {
			t.Errorf("%s: folded", name)
		}
	}
}

// foldedNoPanic asks ifftFolded and turns a panic into an assertion: a guard
// that is only held by the code after it crashing is not held by a test.
func foldedNoPanic(t *testing.T, name string, p *Plan, dst, src []complex128) (folded bool) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s: ifftFolded panicked instead of refusing: %v", name, r)
			folded = false
		}
	}()
	return p.ifftFolded(dst, src)
}

// TestIFFTFoldAccuracy: the folded inverse stays within the library's bound of
// the exact DFT (the twiddle angle reduced exactly, one sum per output) at 1,296
// points, a size that takes the fold.
func TestIFFTFoldAccuracy(t *testing.T) {
	needFold(t)
	const n = 1296
	p := newPlanA(n, arithDefault)
	src := foldInput(n, 7)
	before := ifftFolds.Load()
	got := p.IFFT(make([]complex128, n), src)
	if ifftFolds.Load()-before != 1 {
		t.Fatal("the fold was not taken")
	}
	var worst, ref float64
	for k := range n {
		var s complex128
		for j := range n {
			a := 2 * math.Pi * float64((j*k)%n) / n
			s += src[j] * cmplx.Rect(1, a)
		}
		s /= n
		worst = math.Max(worst, cmplx.Abs(got[k]-s))
		ref = math.Max(ref, cmplx.Abs(s))
	}
	if worst > 1e-14*ref*math.Log2(n) {
		t.Fatalf("max error %g against the DFT, scale %g", worst, ref)
	}
}
