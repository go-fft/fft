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
		for n, f := range map[int][]int{1080: {15, 6, 12}, 1920: {12, 20, 8}, 1296: {6, 6, 3, 12}} {
			if c, ok := got[n]; !ok || !slices.Equal(c.factors, f) || c.fuse != fmaAll {
				t.Fatalf("route on, %d: %+v", n, c)
			}
		}
		if in != nil && (len(got) != 5 || !slices.Equal(got[128].factors, []int{8, 4, 4})) {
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
	// Every length whose FMA plan the route changes or whose kernels it
	// touches: complex 1440, 1080, 1920, 2160, 1296 and the RFFTs of 2880,
	// 2160, 3840 and 2592 (complex halves 1440, 1080, 1920, 1296), forward
	// and inverse.
	type out struct {
		c [][]complex128
		f [][]float64
	}
	cl := []int{1440, 1080, 1920, 2160, 1296}
	rl := []int{2880, 2160, 3840, 2592}
	run := func() (o []out, f [][]int) {
		forgetAllPlans()
		for _, opt := range []Options{{Exact: true}, {NoFMA: true}} {
			var u out
			for _, n := range cl {
				x := accComplexF64(n, 3)
				p := NewPlanWith(n, opt)
				u.c = append(u.c, p.FFT(make([]complex128, n), x), p.IFFT(make([]complex128, n), x))
			}
			for _, n := range rl {
				xr := make([]float64, n)
				for i := range xr {
					xr[i] = real(accComplexF64(n, 4)[i])
				}
				rp := NewRealPlanWith(n, opt)
				spec := rp.RFFT(make([]complex128, n/2+1), xr)
				u.c = append(u.c, spec)
				u.f = append(u.f, rp.IRFFT(make([]float64, n), slices.Clone(spec)))
			}
			o = append(o, u)
		}
		for _, n := range cl {
			f = append(f, skFactorize(n))
		}
		return o, f
	}
	off := cloneFMATable(fmaTable)
	delete(off, 1440) // v0.49.3's table: no entries for these lengths
	delete(off, 1080)
	delete(off, 1920)
	delete(off, 1296)
	fmaTable = zen4Zmm512FMATable(off, false)
	want, wantF := run()
	fmaTable = zen4Zmm512FMATable(cloneFMATable(fmaTable), true)
	if got := fmaFactors(1440); !slices.Equal(got, []int{12, 10, 12}) {
		t.Fatalf("fmaFactors(1440) = %v with the route on", got)
	}
	if got := fmaFactors(1296); !slices.Equal(got, []int{6, 6, 3, 12}) {
		t.Fatalf("fmaFactors(1296) = %v with the route on", got)
	}
	got, gotF := run()
	for i, n := range cl {
		if !slices.Equal(gotF[i], wantF[i]) {
			t.Errorf("skFactorize(%d) = %v with the route on, %v without", n, gotF[i], wantF[i])
		}
	}
	for k := range want {
		for i := range want[k].c {
			if !slices.Equal(got[k].c[i], want[k].c[i]) {
				t.Errorf("arithmetic %d: complex output %d changed bits with the route on", k, i)
			}
		}
		for i := range want[k].f {
			if !slices.Equal(got[k].f[i], want[k].f[i]) {
				t.Errorf("arithmetic %d: IRFFT %d changed bits with the route on", k, i)
			}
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
