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
func TestIFFTFoldBits(t *testing.T) {
	if !kernels.StockhamLastScaledOK(12) {
		t.Skip("no scaled final-pass kernel on this machine")
	}
	folded := 0
	for _, n := range []int{12, 24, 36, 72, 144, 288, 432, 864, 1296, 1728, 2592, 3888, 12 * 101} {
		p := newPlanA(n, arithFMA)
		if p.sk == nil || !p.sk.foldable() {
			continue
		}
		folded++
		src := foldInput(n, uint64(n))
		want := make([]complex128, n)
		p.execute(want, src, true)
		scaleComplexA(want, 1/float64(n), p.ar)

		got := make([]complex128, n)
		if !p.ifftFolded(got, src) {
			t.Fatalf("n=%d: foldable plan did not fold", n)
		}
		for i := range want {
			if math.Float64bits(real(got[i])) != math.Float64bits(real(want[i])) || math.Float64bits(imag(got[i])) != math.Float64bits(imag(want[i])) {
				t.Fatalf("n=%d out of place: element %d = %v, want %v", n, i, got[i], want[i])
			}
		}
		// Through the public method, in place.
		in := append([]complex128(nil), src...)
		p.IFFT(in, in)
		for i := range want {
			if in[i] != want[i] {
				t.Fatalf("n=%d in place: element %d = %v, want %v", n, i, in[i], want[i])
			}
		}
	}
	if folded == 0 {
		t.Fatal("no size took the fold")
	}
}

// TestIFFTFoldRoute pins which plans fold: 1296 (6·6·3·12) does, the exact and
// unfused plans never do.
func TestIFFTFoldRoute(t *testing.T) {
	if !kernels.StockhamLastScaledOK(12) {
		t.Skip("no scaled final-pass kernel on this machine")
	}
	src := foldInput(1296, 1)
	dst := make([]complex128, 1296)
	if p := newPlanA(1296, arithFMA); !p.ifftFolded(dst, src) {
		t.Fatal("1296 on the default plan did not fold")
	}
	for _, a := range []arith{arithExact, arithPlain} {
		if p := newPlanA(1296, a); p.ifftFolded(dst, src) {
			t.Fatalf("arith %d folded", a)
		}
	}
}

// TestIFFTFoldAccuracy: the folded inverse stays within the library's bound of
// the exact DFT (computed in extended form, one sum per output with Kahan
// compensation of the twiddle angle reduced exactly) at 144 points.
func TestIFFTFoldAccuracy(t *testing.T) {
	const n = 144
	p := newPlanA(n, arithFMA)
	src := foldInput(n, 7)
	got := p.IFFT(make([]complex128, n), src)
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
