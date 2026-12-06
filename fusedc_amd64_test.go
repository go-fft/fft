package fft

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// The small fused complex128 kernels (64 = 16x4 and 128 = 16x8 points) run where
// AVX-512 F and DQ do and their gates are set (a Zen 4); they report false
// elsewhere.

// fusedCCase is one small kernel as the tests see it: A x B points, its gates
// and its entry points.
type fusedCCase struct {
	n, a, b int
	on      *bool // the kernel's gate
	enabled *bool // the plan route's
	prepare func()
	run     func(dst, src []complex128, inv bool) bool
	table   func(inv bool) []float64
	routed  func(p *Plan) bool
}

var fusedCCases = []fusedCCase{
	{64, 16, 4, &kernels.Fused64On, &fused64Enabled, kernels.Fused64Prepare,
		func(dst, src []complex128, inv bool) bool {
			return kernels.Fused64((*[64]complex128)(dst), (*[64]complex128)(src), inv)
		}, kernels.Fused64Table, func(p *Plan) bool { return p.f64 }},
	{128, 16, 8, &kernels.Fused128On, &fused128Enabled, kernels.Fused128Prepare,
		func(dst, src []complex128, inv bool) bool {
			return kernels.Fused128((*[128]complex128)(dst), (*[128]complex128)(src), inv)
		}, kernels.Fused128Table, func(p *Plan) bool { return p.f128 }},
}

// forFusedC runs f once per small kernel, as a subtest.
func forFusedC(t *testing.T, f func(t *testing.T, c fusedCCase)) {
	for _, c := range fusedCCases {
		c := c
		t.Run(fmt.Sprint(c.n), func(t *testing.T) { f(t, c) })
	}
}

// enable turns the kernel's own gate on for a test on any AVX-512 host and
// restores it.
func (c fusedCCase) enable(t testing.TB) {
	t.Helper()
	skipNoFused(t)
	isolatePlans(t)
	c.prepare()
	old := *c.on
	*c.on = true
	t.Cleanup(func() { *c.on = old })
}

// force turns the plan route on (and the default's fusing where the CPU has
// FMA3) for a test, and restores them.
func (c fusedCCase) force(t testing.TB) {
	t.Helper()
	isolatePlans(t)
	e, a, d := *c.enabled, fmaAvailable, defaultFuses
	t.Cleanup(func() { *c.enabled, fmaAvailable, defaultFuses = e, a, d })
	*c.enabled, fmaAvailable, defaultFuses = true, kernels.UseFMA, true
}

// must runs the kernel and fails the test if it refuses.
func (c fusedCCase) must(t testing.TB, dst, src []complex128, inv bool) {
	t.Helper()
	if !c.run(dst, src, inv) {
		t.Fatalf("the fused %d kernel refused with its gate on", c.n)
	}
}

func (c fusedCCase) bound() float64 { return accBound["c2c"] * eps64 * math.Log2(float64(c.n)) }

// TestFusedCAccuracy holds the kernels, both directions, to the c2c bound
// against the double-double oracle on random data, an impulse, a constant, a tone
// and data over many binades.
func TestFusedCAccuracy(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		c.enable(t)
		n := c.n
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
			tone[i] = complex(math.Cos(2*math.Pi*5*float64(i)/float64(n)), math.Sin(2*math.Pi*5*float64(i)/float64(n)))
			wide[i] = complex(f()*math.Exp2(float64(i%40-20)), f()*math.Exp2(float64((i*7)%40-20)))
		}
		inputs["constant"], inputs["tone"], inputs["wide"] = cst, tone, wide
		for name, x := range inputs {
			for _, inv := range []bool{false, true} {
				want := ddDFT(cddFromC(x), inv)
				got := make([]complex128, n)
				c.must(t, got, x, inv)
				if e := errC(got, want); e > c.bound() {
					t.Errorf("%s inverse=%v: relative RMS error %.3g, above the bound %.3g", name, inv, e, c.bound())
				}
			}
		}
	})
}

// fusedCImpulseCap is the largest absolute error of any output of any impulse, 1
// or i at any position: the transform of an impulse is a row of roots of unity,
// so every table entry and every in-register constant is read by some impulse
// with both parts nonzero. TestFusedCImpulses logs the worst observed; with the
// cap at 2e-15 a twiddle off by 1e-14 anywhere fails (the mutation test proves it).
const fusedCImpulseCap = 2e-15

// worstImpulse is the largest absolute error over the impulses at the given
// positions (nil: all), 1 and i, one direction, and where it was.
func (c fusedCCase) worstImpulse(t testing.TB, inv bool, positions []int) (worst float64, at [2]int) {
	t.Helper()
	n := c.n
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
			c.must(t, got, x, inv)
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

// TestFusedCImpulses: every unit impulse (1 and i), both directions, against the
// exact root of unity it must produce, to fusedCImpulseCap.
func TestFusedCImpulses(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		c.enable(t)
		for _, inv := range []bool{false, true} {
			w, at := c.worstImpulse(t, inv, nil)
			t.Logf("inverse=%v: worst absolute error %.3g at impulse %d, output %d", inv, w, at[0], at[1])
			if w > fusedCImpulseCap {
				t.Errorf("inverse=%v: impulse %d, output %d: error %.3g above the cap %.3g", inv, at[0], at[1], w, fusedCImpulseCap)
			}
		}
	})
}

// TestFusedCImpulseMutation: a table entry off by 1e-14 fails the impulse test
// at the columns that read it; one off by an ulp passes. EVERY entry of each
// table is mutated (the tables are small): entry (group g, k1, lane l) is read
// by the impulses at positions B*a + 4g + l.
func TestFusedCImpulseMutation(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		c.enable(t)
		for _, inv := range []bool{false, true} {
			tab := c.table(inv)
			if want := c.b / 4 * (c.a - 1) * 16; len(tab) != want {
				t.Fatalf("the table is %d floats, not %d", len(tab), want)
			}
			for idx := range tab {
				entry, within := idx/16, idx%16
				g := entry / (c.a - 1)
				lane := (within % 8) / 2
				var pos []int
				for a := 0; a < c.a; a++ {
					pos = append(pos, c.b*a+4*g+lane)
				}
				saved := tab[idx]
				tab[idx] = saved + 1e-14
				w, _ := c.worstImpulse(t, inv, pos)
				tab[idx] = saved
				if w <= fusedCImpulseCap {
					t.Fatalf("inverse=%v: table[%d] off by 1e-14 gives worst error %.3g at its columns, under the cap", inv, idx, w)
				}
			}
			saved := tab[3]
			tab[3] = math.Nextafter(saved, 2)
			w, _ := c.worstImpulse(t, inv, nil)
			tab[3] = saved
			if w > fusedCImpulseCap {
				t.Fatalf("inverse=%v: an ulp in table[3] fails the cap: %.3g", inv, w)
			}
		}
	})
}

// TestFusedCInPlace: dst may alias src (step 1 reads all of src before step 2
// writes dst).
func TestFusedCInPlace(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		c.enable(t)
		for _, inv := range []bool{false, true} {
			x := accComplexF64(c.n, 3)
			want := make([]complex128, c.n)
			c.must(t, want, x, inv)
			buf := append([]complex128(nil), x...)
			c.must(t, buf, buf, inv)
			for i := range buf {
				if buf[i] != want[i] {
					t.Fatalf("inverse=%v: in place differs at %d: %v vs %v", inv, i, buf[i], want[i])
				}
			}
		}
	})
}

// TestFusedCRefusesGateOff: with its gate off a kernel refuses and writes
// nothing, on any CPU class (the generic class has no AVX-512 to run it).
func TestFusedCRefusesGateOff(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		old := *c.on
		*c.on = false
		t.Cleanup(func() { *c.on = old })
		dst := make([]complex128, c.n)
		if c.run(dst, make([]complex128, c.n), false) {
			t.Fatalf("the fused %d kernel ran with its gate off", c.n)
		}
		wrap := fused64Run
		if c.n == 128 {
			wrap = fused128Run
		}
		if wrap(dst, make([]complex128, c.n), false) {
			t.Fatalf("the fused %d plan wrapper ran with its gate off", c.n)
		}
		for i, v := range dst {
			if v != 0 {
				t.Fatalf("dst[%d] = %v written by a refusing kernel", i, v)
			}
		}
	})
}

// TestFusedCGateIsLive: a kernel reads its gates at every call, writes nothing
// when one is off, and the plan then falls back to its passes.
func TestFusedCGateIsLive(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		c.enable(t)
		c.force(t)
		p := NewPlan(c.n)
		if !c.routed(p) {
			t.Fatal("the forced plan does not take the kernel")
		}
		x := accComplexF64(c.n, 31)
		want := ddDFT(cddFromC(x), false)
		sentinel := complex(7, 7)
		for name, gate := range map[string]*bool{"its gate": c.on, "UseStockhamAVX512": &kernels.UseStockhamAVX512} {
			*gate = false
			dst := make([]complex128, c.n)
			for i := range dst {
				dst[i] = sentinel
			}
			ran := c.run(dst, x, false)
			e := errC(p.FFT(make([]complex128, c.n), x), want)
			*gate = true
			if ran {
				t.Errorf("%s off: the kernel ran", name)
			}
			for i := range dst {
				if dst[i] != sentinel {
					t.Fatalf("%s off: dst[%d] was written", name, i)
				}
			}
			if e > c.bound() {
				t.Errorf("%s off: the plan's fallback passes give %.3g", name, e)
			}
		}
	})
}

// TestFusedCRouting: a fused default plan takes its kernel; Exact and NoFMA
// plans, other lengths, and a plan built while the route is off never do.
func TestFusedCRouting(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		isolatePlans(t)
		defer func(e, a, d bool) { *c.enabled, fmaAvailable, defaultFuses = e, a, d }(*c.enabled, fmaAvailable, defaultFuses)
		*c.enabled, fmaAvailable, defaultFuses = true, true, true
		// 64 and 128 are powers of two: without AVX2 (the simulated generic
		// class) they are iterative plans and take no kernel.
		if want := !noAVX2(); c.routed(NewPlan(c.n)) != want || c.routed(NewPlanWith(c.n, Options{FMA: true})) != want {
			t.Errorf("a default or FMA plan: takes the fused kernel = %v, want %v", !want, want)
		}
		for name, o := range map[string]Options{"Exact": {Exact: true}, "NoFMA": {NoFMA: true}} {
			if p := NewPlanWith(c.n, o); p.f64 || p.f128 {
				t.Errorf("%s plan takes a fused kernel", name)
			}
		}
		for _, n := range []int{32, 60, 64, 96, 128, 192, 256} {
			if p := NewPlan(n); n != c.n && c.routed(p) {
				t.Errorf("plan of %d points takes the fused %d kernel", n, c.n)
			}
		}
		*c.enabled = false
		if c.routed(newPlanA(c.n, arithDefault)) {
			t.Error("a plan built while the route is off takes the fused kernel")
		}
	})
}

// TestFusedCPlan holds the public plan, in four arithmetics and with the route
// forced on (through the kernel where AVX-512 runs, through the plan's passes
// where the kernel refuses), to the bound: forward, inverse and round trip.
func TestFusedCPlan(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		if kernels.UseStockhamAVX512 {
			c.enable(t)
		}
		c.force(t)
		n := c.n
		x := accComplexF64(n, 5)
		for _, o := range []Options{{}, {FMA: true}, {Exact: true}, {NoFMA: true}} {
			p := NewPlanWith(n, o)
			got := p.FFT(make([]complex128, n), x)
			if e := errC(got, ddDFT(cddFromC(x), false)); e > c.bound() {
				t.Errorf("%+v forward: %.3g above %.3g", o, e, c.bound())
			}
			got = p.IFFTNorm(make([]complex128, n), x, NormForward)
			if e := errC(got, ddDFT(cddFromC(x), true)); e > c.bound() {
				t.Errorf("%+v inverse: %.3g above %.3g", o, e, c.bound())
			}
			back := p.IFFT(make([]complex128, n), p.FFT(make([]complex128, n), x))
			for i := range x {
				if d := back[i] - x[i]; math.Hypot(real(d), imag(d)) > 1e-14 {
					t.Fatalf("%+v round trip differs at %d by %g", o, i, d)
				}
			}
		}
	})
}

// routeOn forces the plan route on, and the kernel's own gate too where AVX-512
// runs, so that the callers of Plan.execute run the kernel on any AVX-512 host
// and the plan's passes elsewhere.
func (c fusedCCase) routeOn(t *testing.T) {
	t.Helper()
	if kernels.UseStockhamAVX512 {
		c.enable(t)
	}
	c.force(t)
}

// reaches fails the test unless run's output depends on the kernel's tables:
// the witness that a caller of Plan.execute really goes through the kernel. It
// does nothing where the kernel cannot run.
func (c fusedCCase) reaches(t *testing.T, what string, run func() []float64) {
	t.Helper()
	if !kernels.UseStockhamAVX512 {
		return
	}
	want := slices.Clone(run())
	fwd, inv := c.table(false), c.table(true)
	f0, i0 := fwd[0], inv[0]
	fwd[0], inv[0] = f0+0.25, i0+0.25
	got := slices.Clone(run())
	fwd[0], inv[0] = f0, i0
	if slices.Equal(got, want) {
		t.Errorf("%s does not read the fused %d kernel's table: it does not run the kernel", what, c.n)
	}
}

// TestFusedCRealPlan: the half-length complex plan of a real transform of 128 or
// 256 points is a Plan of 64 or 128, so RFFT and IRFFT of those lengths take the
// kernel, and stay within the real-transform bound against the oracle.
func TestFusedCRealPlan(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		c.routeOn(t)
		n := 2 * c.n
		p := NewRealPlan(n)
		if kernels.UseFMA && (p.half == nil || !c.routed(p.half)) {
			t.Fatalf("the half plan of a real transform of %d points does not take the fused kernel", n)
		}
		bound := accBound["r2c"] * eps64 * math.Log2(float64(n))
		x := accRealF64(n, 9)
		spec := oRFFT(cddFromR(x))
		got := make([]complex128, n/2+1)
		if e := errC(p.RFFT(got, x), spec); e > bound {
			t.Errorf("RFFT %d: relative RMS error %.3g above the bound %.3g", n, e, bound)
		}
		s := accSpectrum[complex128](spec, n)
		back := make([]float64, n)
		if e := errR(p.IRFFT(back, s), oIRFFT(cddFromC(s), n)); e > bound {
			t.Errorf("IRFFT %d: relative RMS error %.3g above the bound %.3g", n, e, bound)
		}
		c.reaches(t, "RFFT", func() []float64 { return asFloats(p.RFFT(got, x)) })
		c.reaches(t, "IRFFT", func() []float64 { return p.IRFFT(back, s) })
	})
}

// TestFusedCPlanNBlocked: a PlanN whose first axis has 64 or 128 points and is
// not run as strips gathers its lines and executes the axis plan on each
// (blockedLines), so those lines take the kernel; both directions stay within
// the c2cN bound against the N-D oracle.
func TestFusedCPlanNBlocked(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		isolatePlans(t)
		c.routeOn(t)
		defer func(s bool) { stripAxes = s }(stripAxes)
		stripAxes = false
		shape := []int{c.n, 3}
		size := c.n * 3
		p := NewPlanN(shape...)
		if p.strips[0] != nil {
			t.Fatal("the first axis runs as strips with stripAxes off")
		}
		if !c.routed(p.axes[0]) {
			// The axis was swapped for its plan without radix 16, which has no
			// fused kernel: give it the 1-D plan, as an axis that is not swapped has.
			t.Logf("the axis plan of %d points is the no-16 plan here: replaced by the 1-D plan", c.n)
			p.axes[0] = NewPlan(c.n)
		}
		if kernels.UseFMA && !c.routed(p.axes[0]) {
			t.Fatal("the axis plan does not take the fused kernel")
		}
		bound := accBound["c2cN"] * eps64 * math.Log2(float64(size))
		x := accComplexF64(size, uint64(size))
		got := make([]complex128, size)
		for _, inv := range []bool{false, true} {
			run := func() []float64 {
				if inv {
					return asFloats(p.IFFT(got, x))
				}
				return asFloats(p.FFT(got, x))
			}
			run()
			if e := errC(got, oFFTN(cddFromC(x), shape, allAxes(len(shape)), inv)); e > bound {
				t.Errorf("shape %v inverse=%v: relative RMS error %.3g above the bound %.3g", shape, inv, e, bound)
			}
			c.reaches(t, fmt.Sprintf("PlanN %v inverse=%v", shape, inv), run)
		}
	})
}

// TestFusedCMDCT: off its own fused route, an MDCT of N = 256 or 512 samples
// runs a DCT-IV kernel whose half-length complex plan has 64 or 128 points, so
// MDCT and IMDCT take the kernel, and stay within the MDCT bound against the
// double-double definition.
func TestFusedCMDCT(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		c.routeOn(t)
		n := 4 * c.n
		m := n / 2
		p := newMDCTPlan(n, false)
		if p.k == nil || p.k.half == nil || p.k.half.n != c.n {
			t.Fatalf("the MDCT of %d samples has no half plan of %d points", n, c.n)
		}
		if kernels.UseFMA && !c.routed(p.k.half) {
			t.Fatalf("the half plan of the MDCT of %d samples does not take the fused kernel", n)
		}
		bound := mdctC64 * eps64 * math.Log2(float64(n))
		x, co := accRealF64(n, 3), accRealF64(m, 13)
		coef, back := make([]float64, m), make([]float64, n)
		if e := errR(p.MDCT(coef, x, 1), oMDCT(cddFromR(x), m, false)); e > bound {
			t.Errorf("MDCT %d: relative RMS error %.3g above the bound %.3g", n, e, bound)
		}
		if e := errR(p.IMDCT(back, co, 1), oMDCT(cddFromR(co), m, true)); e > bound {
			t.Errorf("IMDCT %d: relative RMS error %.3g above the bound %.3g", n, e, bound)
		}
		c.reaches(t, "MDCT", func() []float64 { return p.MDCT(coef, x, 1) })
		c.reaches(t, "IMDCT", func() []float64 { return p.IMDCT(back, co, 1) })
	})
}

// TestFusedCExactUnchanged: the Exact and NoFMA plans compute the same bits
// whether the route is on or off (they never take it). The kernel's own gate is
// on where AVX-512 runs, so a plan that took the route would run the kernel and
// change its bits.
func TestFusedCExactUnchanged(t *testing.T) {
	forFusedC(t, func(t *testing.T, c fusedCCase) {
		if kernels.UseStockhamAVX512 {
			c.enable(t)
		}
		x := accComplexF64(c.n, 9)
		for _, o := range []Options{{Exact: true}, {NoFMA: true}} {
			var outs [2][]complex128
			for i, on := range []bool{false, true} {
				func() {
					isolatePlans(t)
					defer func(e bool) { *c.enabled = e }(*c.enabled)
					*c.enabled = on
					outs[i] = NewPlanWith(c.n, o).FFT(make([]complex128, c.n), x)
				}()
			}
			for k := range outs[0] {
				if outs[0][k] != outs[1][k] {
					t.Fatalf("%+v: output %d differs with the route on", o, k)
				}
			}
		}
	})
}

func BenchmarkFusedC(b *testing.B) {
	for _, c := range fusedCCases {
		c.enable(b)
		src := accComplexF64(c.n, 1)
		dst := make([]complex128, c.n)
		b.Run(fmt.Sprintf("%d/kernel-fwd", c.n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				c.run(dst, src, false)
			}
		})
		for _, o := range []struct {
			name string
			o    Options
		}{{"default", Options{}}, {"exact", Options{Exact: true}}} {
			p := NewPlanWith(c.n, o.o)
			b.Run(fmt.Sprintf("%d/plan-%s-fwd", c.n, o.name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					p.FFT(dst, src)
				}
			})
		}
	}
}
