package fft

import (
	"math"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// The fused 512-point kernel runs where AVX-512 F and DQ do and
// kernels.Fused512On is set (a Zen 4); it reports false elsewhere.

// enableFused512 turns the kernel's own gate on for a test on any AVX-512 host
// and restores it.
func enableFused512(t testing.TB) {
	t.Helper()
	skipNoFused(t)
	isolatePlans(t)
	kernels.Fused512Prepare()
	old := kernels.Fused512On
	kernels.Fused512On = true
	t.Cleanup(func() { kernels.Fused512On = old })
}

// runFused512 runs the kernel and fails the test if it refuses.
func runFused512(t testing.TB, dst, src []complex128, inv bool) {
	t.Helper()
	if !kernels.Fused512((*[512]complex128)(dst), (*[512]complex128)(src), inv) {
		t.Fatal("the fused 512 kernel refused with its gate on")
	}
}

// fused512Bound is the stated bound of the kernel: the c2c bound of the accuracy
// contract (go-fft/fft#121), a relative RMS error against the double-double
// oracle of accBound["c2c"] * eps * log2(512).
func fused512Bound() float64 { return accBound["c2c"] * eps64 * math.Log2(512) }

// TestFused512Accuracy holds the kernel, both directions, to the c2c bound
// against the double-double oracle on random data, an impulse, a constant, a tone
// and data over many binades.
func TestFused512Accuracy(t *testing.T) {
	enableFused512(t)
	const n = 512
	inputs := map[string][]complex128{}
	for seed := uint64(1); seed <= 6; seed++ {
		inputs["random"+string(rune('0'+seed))] = accComplexF64(n, seed)
	}
	imp := make([]complex128, n)
	imp[1] = 1
	inputs["impulse"] = imp
	cst := make([]complex128, n)
	tone := make([]complex128, n)
	wide := make([]complex128, n)
	f := randSeq(n, 77)
	for i := range cst {
		cst[i] = complex(0.75, -0.25)
		tone[i] = complex(math.Cos(2*math.Pi*5*float64(i)/n), math.Sin(2*math.Pi*5*float64(i)/n))
		wide[i] = complex(f()*math.Exp2(float64(i%40-20)), f()*math.Exp2(float64((i*7)%40-20)))
	}
	inputs["constant"], inputs["tone"], inputs["wide"] = cst, tone, wide
	bound := fused512Bound()
	worst := 0.0
	for name, x := range inputs {
		for _, inv := range []bool{false, true} {
			want := ddDFT(cddFromC(x), inv)
			got := make([]complex128, n)
			runFused512(t, got, x, inv)
			e := errC(got, want)
			worst = math.Max(worst, e)
			if e > bound {
				t.Errorf("%s inverse=%v: relative RMS error %.3g, above the bound %.3g", name, inv, e, bound)
			}
		}
	}
	t.Logf("worst relative RMS error %.3g, bound %.3g", worst, bound)
}

// fused512ImpulseCap is the largest absolute error of any output of any impulse,
// 1 or i at any of the 512 positions: the transform of an impulse is a row of
// roots of unity, so every table entry and every in-register constant is read by
// some impulse with both parts nonzero. TestFused512Impulses logs the worst
// observed; the cap is 2e-15, so a twiddle off by 1e-14 anywhere fails (the
// mutation test proves it).
const fused512ImpulseCap = 2e-15

// worstImpulse512 is the largest absolute error over the impulses at the given
// positions (nil: all 512), 1 and i, one direction, and where it was.
func worstImpulse512(t testing.TB, inv bool, positions []int) (worst float64, at [2]int) {
	t.Helper()
	const n = 512
	roots := ddRoots(n) // roots[k] = exp(-2πik/n)
	if positions == nil {
		for j := 0; j < n; j++ {
			positions = append(positions, j)
		}
	}
	x := make([]complex128, n)
	got := make([]complex128, n)
	for _, j := range positions {
		for _, unit := range []int{0, 1} {
			x[j] = 1
			if unit == 1 {
				x[j] = 1i
			}
			runFused512(t, got, x, inv)
			x[j] = 0
			for k := 0; k < n; k++ {
				w := roots[(j*k)%n]
				wr, wi := w.re, w.im
				if inv {
					wi = ddNeg(wi)
				}
				if unit == 1 { // times i: (wr + i wi) i = -wi + i wr
					wr, wi = ddNeg(wi), wr
				}
				dr := (real(got[k]) - wr.hi) - wr.lo
				di := (imag(got[k]) - wi.hi) - wi.lo
				if e := math.Max(math.Abs(dr), math.Abs(di)); e > worst {
					worst, at = e, [2]int{j, k}
				}
			}
		}
	}
	return
}

// TestFused512Impulses: every unit impulse (1 and i), both directions, against
// the exact root of unity it must produce, to fused512ImpulseCap (as
// TestFused1024Impulses).
func TestFused512Impulses(t *testing.T) {
	enableFused512(t)
	for _, inv := range []bool{false, true} {
		w, at := worstImpulse512(t, inv, nil)
		t.Logf("inverse=%v: worst absolute error %.3g at impulse %d, output %d", inv, w, at[0], at[1])
		if w > fused512ImpulseCap {
			t.Errorf("inverse=%v: impulse %d, output %d: error %.3g above the cap %.3g", inv, at[0], at[1], w, fused512ImpulseCap)
		}
	}
}

// TestFused512ImpulseMutation: a table entry off by 1e-14 fails the impulse test
// at the columns that read it; one off by an ulp passes. Every 13th entry of each
// table is mutated (an entry (group g, k1, lane l) is read by the impulses at
// positions 32a + 4g + l, a < 16), and the in-table position of every entry kind
// (real and imaginary, even and odd copy) is covered by the stride being coprime
// to 16.
func TestFused512ImpulseMutation(t *testing.T) {
	enableFused512(t)
	for _, inv := range []bool{false, true} {
		tab := kernels.Fused512Table(inv)
		for idx := 0; idx < len(tab); idx += 13 {
			entry, within := idx/16, idx%16
			g := entry / 15
			lane := (within % 8) / 2
			var pos []int
			for a := 0; a < 16; a++ {
				pos = append(pos, 32*a+4*g+lane)
			}
			saved := tab[idx]
			tab[idx] = saved + 1e-14
			w, _ := worstImpulse512(t, inv, pos)
			tab[idx] = saved
			if w <= fused512ImpulseCap {
				t.Fatalf("inverse=%v: table[%d] off by 1e-14 gives worst error %.3g at its columns, under the cap", inv, idx, w)
			}
		}
		saved := tab[3]
		tab[3] = math.Nextafter(saved, 2)
		w, _ := worstImpulse512(t, inv, []int{0, 1, 5, 32, 77})
		tab[3] = saved
		if w > fused512ImpulseCap {
			t.Fatalf("inverse=%v: an ulp in table[3] fails the cap: %.3g", inv, w)
		}
	}
}

// TestFused512InPlace: dst may alias src (pass 1 reads all of src before pass 2
// writes dst).
func TestFused512InPlace(t *testing.T) {
	enableFused512(t)
	x := accComplexF64(512, 3)
	want := make([]complex128, 512)
	runFused512(t, want, x, false)
	buf := append([]complex128(nil), x...)
	runFused512(t, buf, buf, false)
	for i := range buf {
		if buf[i] != want[i] {
			t.Fatalf("in place differs at %d: %v vs %v", i, buf[i], want[i])
		}
	}
}

// TestFused512GateIsLive: the kernel reads its gates at every call, as the 256
// one does.
func TestFused512GateIsLive(t *testing.T) {
	enableFused512(t)
	isolatePlans(t)
	defer func(e, a, d bool) { fused512Enabled, fmaAvailable, defaultFuses = e, a, d }(fused512Enabled, fmaAvailable, defaultFuses)
	fused512Enabled, fmaAvailable, defaultFuses = true, kernels.UseFMA, true
	p := NewPlan(512)
	x := accComplexF64(512, 31)
	want := ddDFT(cddFromC(x), false)
	sentinel := complex(7, 7)
	for name, off := range map[string]func() func(){
		"Fused512On":        func() func() { kernels.Fused512On = false; return func() { kernels.Fused512On = true } },
		"UseStockhamAVX512": func() func() { kernels.UseStockhamAVX512 = false; return func() { kernels.UseStockhamAVX512 = true } },
	} {
		restore := off()
		dst := make([]complex128, 512)
		for i := range dst {
			dst[i] = sentinel
		}
		if kernels.Fused512((*[512]complex128)(dst), (*[512]complex128)(x), false) {
			t.Errorf("%s off: the kernel ran", name)
		}
		for i := range dst {
			if dst[i] != sentinel {
				t.Fatalf("%s off: dst[%d] was written", name, i)
			}
		}
		if p.sk != nil && p.sk.f512 {
			if e := errC(p.FFT(make([]complex128, 512), x), want); e > fused512Bound() {
				t.Errorf("%s off: the plan's fallback passes give %.3g", name, e)
			}
		}
		restore()
	}
}

// TestFused512Routing: a fused default plan of 512 points takes the kernel;
// Exact and NoFMA plans, other lengths, and a plan built while the route is off
// never do.
func TestFused512Routing(t *testing.T) {
	isolatePlans(t)
	defer func(e, a, d bool, m int) {
		fused512Enabled, fmaAvailable, defaultFuses, pow2StockhamMax = e, a, d, m
	}(fused512Enabled, fmaAvailable, defaultFuses, pow2StockhamMax)
	fused512Enabled, fmaAvailable, defaultFuses, pow2StockhamMax = true, true, true, pow2StockhamMaxDefault()
	// Where the machine has no AVX2 (the simulated generic class) a power of
	// two never reaches the Stockham engine (pow2StockhamMaxAMD64): a plan of
	// 512 points is the iterative one, has no sk, and never takes the kernel.
	took := func(p *Plan) bool { return p.sk != nil && p.sk.f512 }
	if want := kernels.UseStockhamAVX2; took(NewPlan(512)) != want || took(NewPlanWith(512, Options{FMA: true})) != want {
		t.Errorf("a default or FMA plan of 512 points: takes the fused kernel = %v, want %v", !want, want)
	}
	for name, o := range map[string]Options{"Exact": {Exact: true}, "NoFMA": {NoFMA: true}} {
		if took(NewPlanWith(512, o)) {
			t.Errorf("%s plan takes the fused kernel", name)
		}
	}
	for _, n := range []int{256, 500, 1024, 2048} {
		if took(NewPlan(n)) {
			t.Errorf("plan of %d points takes the fused 512 kernel", n)
		}
	}
	fused512Enabled = false
	if took(newPlanA(512, arithDefault)) {
		t.Error("a plan built while the route is off takes the fused kernel")
	}
}

// TestFused512ForcedRoute runs a plan of 512 points with the route forced on:
// through the kernel where its gate is on, and through the plan's passes where it
// refuses (no AVX-512), within the bound either way, forward and inverse.
func TestFused512ForcedRoute(t *testing.T) {
	if len(kernels.Fused512Table(false)) != 1920 || len(kernels.Fused512Table(true)) != 1920 {
		t.Fatal("the twiddle tables are not 1920 floats")
	}
	if kernels.UseStockhamAVX512 {
		enableFused512(t)
	}
	isolatePlans(t)
	forceHostSIMD(t)
	defer func(e, a, d bool) { fused512Enabled, fmaAvailable, defaultFuses = e, a, d }(fused512Enabled, fmaAvailable, defaultFuses)
	fused512Enabled, fmaAvailable, defaultFuses = true, kernels.UseFMA, true
	p := NewPlan(512)
	x := accComplexF64(512, 21)
	for _, inv := range []bool{false, true} {
		got := make([]complex128, 512)
		if inv {
			p.IFFTNorm(got, x, NormForward)
		} else {
			p.FFT(got, x)
		}
		if e := errC(got, ddDFT(cddFromC(x), inv)); e > fused512Bound() {
			t.Errorf("inverse=%v: %.3g above the bound", inv, e)
		}
	}
}

// TestFused512Plan holds the public plan, in four arithmetics, to the bound.
func TestFused512Plan(t *testing.T) {
	skipNoFused(t)
	const n = 512
	x := accComplexF64(n, 5)
	bound := fused512Bound()
	for _, o := range []Options{{}, {FMA: true}, {Exact: true}, {NoFMA: true}} {
		p := NewPlanWith(n, o)
		got := p.FFT(make([]complex128, n), x)
		if e := errC(got, ddDFT(cddFromC(x), false)); e > bound {
			t.Errorf("%+v forward: %.3g above %.3g", o, e, bound)
		}
		got = p.IFFTNorm(make([]complex128, n), x, NormForward)
		if e := errC(got, ddDFT(cddFromC(x), true)); e > bound {
			t.Errorf("%+v inverse: %.3g above %.3g", o, e, bound)
		}
		back := p.IFFT(make([]complex128, n), p.FFT(make([]complex128, n), x))
		for i := range x {
			if d := back[i] - x[i]; math.Hypot(real(d), imag(d)) > 1e-14 {
				t.Fatalf("%+v round trip differs at %d by %g", o, i, d)
			}
		}
	}
}

// TestFused512PlanNRows holds PlanN transforms whose rows are 512 points
// ({1,512}: only rows; {3,512}: rows and a strip axis of 3; {16,512}) to the c2cN
// bound against the double-double N-D oracle, both directions (the inverse
// normalized). With AVX-512 the route is forced on, so the rows run the kernel.
func TestFused512PlanNRows(t *testing.T) {
	if kernels.UseStockhamAVX512 {
		enableFused512(t)
	}
	isolatePlans(t)
	defer func(e, a, d bool) { fused512Enabled, fmaAvailable, defaultFuses = e, a, d }(fused512Enabled, fmaAvailable, defaultFuses)
	fused512Enabled, fmaAvailable, defaultFuses = true, kernels.UseFMA, true
	for _, shape := range [][]int{{1, 512}, {3, 512}, {16, 512}} {
		size := shape[0] * shape[1]
		x := accComplexF64(size, uint64(size))
		p := NewPlanN(shape...)
		bound := accBound["c2cN"] * eps64 * math.Log2(float64(size))
		for _, inv := range []bool{false, true} {
			got := make([]complex128, size)
			if inv {
				p.IFFT(got, x)
			} else {
				p.FFT(got, x)
			}
			want := oFFTN(cddFromC(x), shape, allAxes(len(shape)), inv)
			if e := errC(got, want); e > bound {
				t.Errorf("shape %v inverse=%v: relative RMS error %.3g above the bound %.3g", shape, inv, e, bound)
			}
		}
	}
}

// TestFused512NoAlloc: a plan of 512 points on the fused route allocates nothing
// per transform, either direction.
func TestFused512NoAlloc(t *testing.T) {
	if kernels.UseStockhamAVX512 {
		enableFused512(t)
	}
	isolatePlans(t)
	defer func(e, a, d bool) { fused512Enabled, fmaAvailable, defaultFuses = e, a, d }(fused512Enabled, fmaAvailable, defaultFuses)
	fused512Enabled, fmaAvailable, defaultFuses = true, kernels.UseFMA, true
	p := NewPlan(512)
	x := accComplexF64(512, 9)
	dst := make([]complex128, 512)
	p.FFT(dst, x) // warm the scratch pool of the fallback passes
	p.IFFT(dst, x)
	if a := testing.AllocsPerRun(100, func() { p.FFT(dst, x); p.IFFT(dst, x) }); a != 0 {
		t.Errorf("%v allocations per forward and inverse transform, want 0", a)
	}
}

func BenchmarkFused512(b *testing.B) {
	enableFused512(b)
	const n = 512
	src := accComplexF64(n, 1)
	dst := make([]complex128, n)
	for _, d := range []struct {
		name string
		inv  bool
	}{{"kernel-fwd", false}, {"kernel-inv", true}} {
		b.Run(d.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				kernels.Fused512((*[512]complex128)(dst), (*[512]complex128)(src), d.inv)
			}
		})
	}
	for _, o := range []struct {
		name string
		o    Options
	}{{"default", Options{}}, {"exact", Options{Exact: true}}} {
		p := NewPlanWith(n, o.o)
		b.Run("plan-"+o.name+"-fwd", func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				p.FFT(dst, src)
			}
		})
	}
}
