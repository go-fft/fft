package fft

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// TestRadix6KernelMatchesGo: the 512-bit radix-6 FMA pass (skPass6AVX512FMA)
// has no 256-bit twin, so its reference is the Go pass (bfly6FMA), which it
// follows operation for operation: the same bits for every ido >= 4 (the
// multiples of four, the 2-point and 1-point tails and their sum) and several
// block counts, both directions, and nothing written outside the output. Runs
// where AVX-512 does, with the Zen 4 route forced on.
func TestRadix6KernelMatchesGo(t *testing.T) {
	if !kernels.UseStockhamAVX512 {
		t.Skip("no AVX-512")
	}
	isolatePlans(t)
	defer func(z bool) { kernels.AMDZen4 = z }(kernels.AMDZen4)
	kernels.AMDZen4 = true
	canary := complex(math.Float64frombits(0x3ff1dead0000beef), math.Float64frombits(0xbff2c0de0000f00d))
	sameBits := func(a, b complex128) bool {
		return math.Float64bits(real(a)) == math.Float64bits(real(b)) &&
			math.Float64bits(imag(a)) == math.Float64bits(imag(b))
	}
	const guard = 8
	ran := 0
	for _, lead := range [][]int{nil, {3}, {5}, {4, 2}} {
		for _, tail := range [][]int{{4}, {5}, {3, 2}, {3, 3}, {5, 2}, {4, 3}, {5, 3}, {4, 4}, {5, 4}, {8, 8}} {
			f := slices.Concat(lead, []int{6}, tail)
			n := 1
			for _, r := range f {
				n *= r
			}
			p := newSKPlanFactorsOpt(n, f, true)
			st := &p.stages[len(lead)]
			if st.r != 6 || st.ido < 4 {
				t.Fatalf("factors %v: stage %d is radix %d, ido %d", f, len(lead), st.r, st.ido)
			}
			in := accComplexF64(n, 5)
			for _, inverse := range []bool{false, true} {
				tw := st.twX
				if inverse {
					tw = st.twXc
				}
				gotB, want := make([]complex128, n+2*guard), make([]complex128, n)
				for i := range gotB {
					gotB[i] = canary
				}
				got := gotB[guard : guard+n]
				if !kernels.StockhamPassFMA(6, st.ido, st.l1, in, got, tw, inverse, st.wide) {
					t.Fatalf("factors %v: the radix-6 kernel did not run (ido %d, l1 %d)", f, st.ido, st.l1)
				}
				st.passScalarFMA(want, in, st.l1, inverse)
				for i := range want {
					if !sameBits(got[i], want[i]) {
						t.Fatalf("factors %v ido=%d l1=%d inverse=%v: [%d] = %v, the Go pass %v", f, st.ido, st.l1, inverse, i, got[i], want[i])
					}
				}
				for i := 0; i < guard; i++ {
					for _, j := range []int{i, guard + n + i} {
						if !sameBits(gotB[j], canary) {
							t.Fatalf("factors %v ido=%d l1=%d inverse=%v: guard cell %d written (%v)", f, st.ido, st.l1, inverse, j, gotB[j])
						}
					}
				}
				ran++
			}
		}
	}
	if ran != 80 {
		t.Fatalf("%d passes compared, want 80", ran)
	}
}

// TestRadix6PlanAccuracy: with the Zen 4 route forced on, on any CPU, the FMA
// plan of 1080 is 15·6·12 and that of 1296 is 6·6·3·12, each with fused
// radix-6 passes, and they and the RFFTs of 2160 and 2592 points (complex
// halves 1080 and 1296) stay within the c2c and r2c accuracy bounds
// of the double-double oracle. Off a Zen 4 the radix-6 pass is the
// Go one (bfly6FMA); on one it is the 512-bit kernel.
func TestRadix6PlanAccuracy(t *testing.T) {
	forceFMA(t)
	isolatePlans(t)
	defer func(m map[int]fmaChoice) { fmaTable = m }(fmaTable)
	fmaTable = zen4Zmm512FMATable(cloneFMATable(fmaTable), true)
	forgetAllPlans()
	defer forgetAllPlans()

	for _, c := range []struct {
		n     int
		shape string
	}{
		{1080, "[[15 72] [6 12] [12 1]]"},
		{1296, "[[6 216] [6 36] [3 12] [12 1]]"},
	} {
		radix6PlanAccuracy(t, c.n, c.shape)
	}
}

// radix6PlanAccuracy checks the FMA plan of n complex points (stages wantShape,
// radix 6 fused) and the RFFT of 2n points against the double-double oracle.
func radix6PlanAccuracy(t *testing.T, n int, wantShape string) {
	p := NewPlanWith(n, Options{FMA: true})
	if p.sk == nil {
		t.Fatalf("%d has no Stockham plan", n)
	}
	var shape [][2]int
	fused := true
	for _, st := range p.sk.stages {
		shape = append(shape, [2]int{st.r, st.ido})
		fused = fused && (st.r != 6 || st.fma)
	}
	if fmt.Sprint(shape) != wantShape || !fused {
		t.Fatalf("FMA plan of %d: stages %v (radix 6 fused: %v), want %s fused", n, shape, fused, wantShape)
	}
	for _, inverse := range []bool{false, true} {
		for _, seed := range []uint64{1, 2} {
			x := accComplexF64(n, seed)
			want := oracleMemo(fmt.Sprintf("c2c/%v/%d/%d", inverse, n, seed), func() []cdd {
				return oFFTN(cddFromC(x), []int{n}, []int{0}, inverse)
			})
			dst := make([]complex128, n)
			if inverse {
				p.IFFT(dst, x)
			} else {
				p.FFT(dst, x)
			}
			err := errC(dst, want)
			if r := accRatio(err, n, eps64); r > accBound["c2c"] || math.IsNaN(err) {
				t.Errorf("n=%d inverse=%v seed=%d: ratio %.3f above bound %v", n, inverse, seed, r, accBound["c2c"])
			}
		}
	}

	// The RFFT of 2n points runs the same complex plan: its spectrum is the
	// first half of the complex transform of the real signal.
	m := 2 * n
	xr, xc := make([]float64, m), make([]complex128, m)
	for i, v := range accComplexF64(m, 3) {
		xr[i], xc[i] = real(v), complex(real(v), 0)
	}
	want := oracleMemo(fmt.Sprintf("c2c-real/%d/3", m), func() []cdd {
		return oFFTN(cddFromC(xc), []int{m}, []int{0}, false)
	})
	spec := NewRealPlanWith(m, Options{FMA: true}).RFFT(make([]complex128, m/2+1), xr)
	err := errC(spec, want[:m/2+1])
	if r := accRatio(err, m, eps64); r > accBound["r2c"] || math.IsNaN(err) {
		t.Errorf("RFFT %d: ratio %.3f above bound %v", m, r, accBound["r2c"])
	}
}
