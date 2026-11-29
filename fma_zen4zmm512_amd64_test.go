package fft

import (
	"slices"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// TestZen4Zmm512FMATable: with the route on, the table names complex 1440 as
// 12·10·12 with every pass fused, whatever table it is given (nil included)
// and without disturbing its other entries; with it off the table is returned
// as given. On a Zen 4 with AVX-512 the default table has the entry.
func TestZen4Zmm512FMATable(t *testing.T) {
	if got := zen4Zmm512FMATable(nil, false); got != nil {
		t.Fatalf("route off, nil table: %v", got)
	}
	other := map[int]fmaChoice{128: {factors: []int{8, 4, 4}, fuse: fmaAll}}
	if got := zen4Zmm512FMATable(other, false); len(got) != 1 {
		t.Fatalf("route off changed the table: %v", got)
	}
	for _, in := range []map[int]fmaChoice{nil, {128: other[128]}} {
		got := zen4Zmm512FMATable(in, true)
		c, ok := got[1440]
		if !ok || !slices.Equal(c.factors, []int{12, 10, 12}) || c.fuse != fmaAll {
			t.Fatalf("route on, 1440: %+v", c)
		}
		for n, f := range map[int][]int{1080: {15, 3, 3, 8}, 1920: {12, 20, 8}} {
			if c, ok := got[n]; !ok || !slices.Equal(c.factors, f) || c.fuse != fmaAll {
				t.Fatalf("route on, %d: %+v", n, c)
			}
		}
		if in != nil && (len(got) != 4 || !slices.Equal(got[128].factors, []int{8, 4, 4})) {
			t.Fatalf("route on disturbed the other entries: %v", got)
		}
	}
	if kernels.AMDZen4 && kernels.UseStockhamAVX512 {
		if c, ok := fmaTable[1440]; !ok || !slices.Equal(c.factors, []int{12, 10, 12}) {
			t.Fatalf("default table on a Zen 4 with AVX-512: 1440 = %+v", c)
		}
	}
}

// TestZen4Zmm512KeepsExactAndNoFMA: with the Zen 4 route forced on, on any CPU,
// the FMA plan of 1440 takes 12·10·12 and nothing else moves: skFactorize's
// factorization, and every bit of the Exact and NoFMA transforms of 1440 and of
// an RFFT of 2880 points (its complex half is 1440), forward and inverse, are
// those of the table without the route (v0.49.3).
func TestZen4Zmm512KeepsExactAndNoFMA(t *testing.T) {
	isolatePlans(t)
	defer func(m map[int]fmaChoice) { fmaTable = m }(fmaTable)
	type out struct{ c1, c2, r []complex128 }
	run := func() (o []out, f []int) {
		forgetAllPlans()
		for _, opt := range []Options{{Exact: true}, {NoFMA: true}} {
			x := accComplexF64(1440, 3)
			xr := make([]float64, 2880)
			for i := range xr {
				xr[i] = real(accComplexF64(2880, 4)[i])
			}
			p := NewPlanWith(1440, opt)
			rp := NewRealPlanWith(2880, opt)
			o = append(o, out{
				c1: p.FFT(make([]complex128, 1440), x),
				c2: p.IFFT(make([]complex128, 1440), x),
				r:  rp.RFFT(make([]complex128, 1441), xr),
			})
		}
		return o, skFactorize(1440)
	}
	off := cloneFMATable(fmaTable)
	delete(off, 1440) // v0.49.3's table: no entry for 1440
	fmaTable = zen4Zmm512FMATable(off, false)
	want, wantF := run()
	fmaTable = zen4Zmm512FMATable(cloneFMATable(fmaTable), true)
	if got := fmaFactors(1440); !slices.Equal(got, []int{12, 10, 12}) {
		t.Fatalf("fmaFactors(1440) = %v with the route on", got)
	}
	got, gotF := run()
	if !slices.Equal(gotF, wantF) {
		t.Errorf("skFactorize(1440) = %v with the route on, %v without", gotF, wantF)
	}
	for k := range want {
		if !slices.Equal(got[k].c1, want[k].c1) || !slices.Equal(got[k].c2, want[k].c2) || !slices.Equal(got[k].r, want[k].r) {
			t.Errorf("arithmetic %d: transforms of 1440 or the RFFT of 2880 changed bits with the route on", k)
		}
	}
}

func cloneFMATable(t map[int]fmaChoice) map[int]fmaChoice {
	c := make(map[int]fmaChoice, len(t))
	for k, v := range t {
		c[k] = v
	}
	return c
}
