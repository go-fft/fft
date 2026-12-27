package fft

import (
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// TestIFFTFoldRadix16 covers the plans that end in radix 16: with and without
// the gap scratch (takesGap), with an odd and an even number of stages, fused
// and not, in place and out of place (foldBitsOne). The folded result is
// bit-identical to the unfolded transform followed by the separate 1/n pass, so
// the #121 bound holds as it did.
func TestIFFTFoldRadix16(t *testing.T) {
	isolatePlans(t)
	needFold(t)
	// 1,280 = 5·16·16 ends in radix 16 only with the prime-factor passes
	// (comp2On, restored by needFold) off; 5,120 = 5·8·8·16 already does on
	// its production route, and is kept here with the same settings.
	comp2On, compRadix16On = false, true
	// The routes are filled at package init, so the "generic" lane keeps powers
	// of two off Stockham and has no radix-16 table even once needFold forces
	// the gates on: take the AMD AVX2 ones.
	r16Table, pow2Max := radix16Table, pow2StockhamMax
	t.Cleanup(func() { radix16Table, pow2StockhamMax = r16Table, pow2Max })
	if amdAVX2Route() {
		radix16Table = radix16TableAMD64(true, false, false)
		pow2StockhamMax = pow2StockhamMaxAMD64(true, false)
	}
	type kind struct{ gap, odd bool }
	seen := map[kind]bool{}
	for _, n := range []int{80, 640, 1280, 5120, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768} {
		for _, a := range []arith{arithDefault, arithFMA} {
			p := newPlanA(n, a)
			if p.sk == nil || !p.sk.foldable() || p.f64 || p.f128 || p.f256 || p.f512 || p.f1024 || p.f2048 {
				continue
			}
			last := &p.sk.stages[len(p.sk.stages)-1]
			if last.r != 16 {
				continue
			}
			foldBitsOne(t, n, a)
			seen[kind{takesGap(n), len(p.sk.stages)%2 == 1}] = true
			// The same plan with the last stage's arithmetic flipped: the
			// scaled kernel follows the stage, fused or not.
			if !kernels.UseFMA {
				continue
			}
			last.fma = !last.fma
			src := foldInput(n, uint64(n)+9)
			want := make([]complex128, n)
			p.execute(want, src, true)
			scaleComplexA(want, 1/float64(n), p.ar)
			x := append([]complex128(nil), src...)
			if !p.ifftFolded(x, x) {
				t.Fatalf("n=%d arith %d flipped: did not fold", n, a)
			}
			for i := range want {
				if x[i] != want[i] {
					t.Fatalf("n=%d arith %d fma %v: element %d = %v, want %v", n, a, last.fma, i, x[i], want[i])
				}
			}
		}
	}
	t.Logf("covered (gap, odd stages): %v", seen)
	if !amdAVX2Route() {
		return
	}
	for _, k := range []kind{{true, true}, {false, false}, {false, true}} {
		if !seen[k] {
			t.Errorf("no radix-16 plan with gap=%v odd=%v", k.gap, k.odd)
		}
	}
}

// amdAVX2Route reports the production route of an AMD CPU without the AVX-512
// kernels, where 1,024 points are 8·8·16.
func amdAVX2Route() bool {
	return kernels.UseStockhamAVX2 && !kernels.UseStockhamAVX512 && !kernels.IntelCPU
}

// TestIFFTProductionFolds1024: no forcing. On that route Plan.IFFT of 1,024
// points folds for the default and the FMA plan, never for an unfused one.
func TestIFFTProductionFolds1024(t *testing.T) {
	isolatePlans(t)
	if !amdAVX2Route() {
		t.Skip("not the AMD AVX2 production route")
	}
	const n = 1024
	src := foldInput(n, 13)
	dst := make([]complex128, n)
	for _, c := range []struct {
		name string
		opts Options
		want int64
	}{
		{"default", Options{}, 1},
		{"FMA", Options{FMA: true}, 1},
		{"NoFMA", Options{NoFMA: true}, 0},
		{"Exact", Options{Exact: true}, 0},
	} {
		before := ifftFolds.Load()
		NewPlanWith(n, c.opts).IFFT(dst, src)
		if got := ifftFolds.Load() - before; got != c.want {
			t.Errorf("%s: fold taken %d times, want %d", c.name, got, c.want)
		}
	}
}
