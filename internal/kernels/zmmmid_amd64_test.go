package kernels

import (
	"fmt"
	"math"
	"math/cmplx"
	"reflect"
	"testing"
)

// TestZMMMidKernelSelection: the 512-bit radix-10 and -12 middle passes are
// chosen on a Zen 4 with AVX-512 for ido >= 4, and for nothing else. A pure
// function, so it holds on any machine.
func TestZMMMidKernelSelection(t *testing.T) {
	same := func(a, b any) bool { return reflect.ValueOf(a).Pointer() == reflect.ValueOf(b).Pointer() }
	for _, c := range []struct {
		r, ido        int
		avx512, zen4  bool
		want          skPassFn
		whatItIsNamed string
	}{
		{10, 4, true, true, skPass10AVX512FMA, "radix 10, ido 4"},
		{10, 12, true, true, skPass10AVX512FMA, "radix 10, ido 12"},
		{12, 20, true, true, skPass12AVX512FMA, "radix 12, ido 20"},
		{12, 3, true, true, nil, "ido below four"},
		{12, 1, true, true, nil, "final pass"},
		{10, 12, true, false, nil, "not a Zen 4"},
		{12, 20, false, true, nil, "AVX-512 off"},
		{12, 20, false, false, nil, "neither"},
		{8, 20, true, true, nil, "radix 8 has no kernel here"},
		{16, 20, true, true, nil, "radix 16 has no kernel here"},
		{15, 12, true, true, skPass15AVX512FMA, "radix 15, ido 12"},
		{20, 20, true, true, skPass20AVX512FMA, "radix 20, ido 20"},
		{9, 20, true, true, nil, "radix 9 has no kernel here"},
		{6, 12, true, true, skPass6AVX512FMA, "radix 6, ido 12"},
		{6, 3, true, true, nil, "radix 6, ido below four"},
		{6, 12, true, false, nil, "radix 6, not a Zen 4"},
		{21, 20, true, true, nil, "radix beyond the table"},
		{32, 20, true, true, nil, "radix 32 beyond the table"},
	} {
		got := zmmMidKernel(c.r, c.ido, c.avx512, c.zen4)
		if (got == nil) != (c.want == nil) || got != nil && !same(got, c.want) {
			t.Errorf("zmmMidKernel(%d, %d, avx512=%v, zen4=%v) (%s): wrong kernel", c.r, c.ido, c.avx512, c.zen4, c.whatItIsNamed)
		}
	}
}

// TestZMMMidRouting: StockhamPassFMA hands a radix-6, -10 or -12 twiddled pass to
// the 512-bit kernel, with the 512-bit constants of its direction, exactly
// when the CPU is a Zen 4 with AVX-512, and keeps every other pass on its
// AVX2 FMA kernel. The kernels are replaced by recorders, so this runs, and
// is counted, on every machine: the real ones only run on a Zen 4.
func TestZMMMidRouting(t *testing.T) {
	defer func(a2, a512, z4 bool, p256, zmm [21]skPassFn) {
		UseStockhamAVX2, UseStockhamAVX512, AMDZen4, skPass256FMA, skPassZMMMid = a2, a512, z4, p256, zmm
	}(UseStockhamAVX2, UseStockhamAVX512, AMDZen4, skPass256FMA, skPassZMMMid)

	type call struct {
		who     string
		k       *float64
		ido, l1 int
	}
	var got []call
	rec := func(who string) skPassFn {
		return func(cc, ch, tw *complex128, k *float64, ido, l1 int) { got = append(got, call{who, k, ido, l1}) }
	}
	for _, r := range []int{8, 10, 12} {
		skPass256FMA[r] = rec("avx2")
	}
	skPassZMMMid[6], skPassZMMMid[10], skPassZMMMid[12] = rec("zmm"), rec("zmm"), rec("zmm")
	UseStockhamAVX2 = true

	// Radix 6 has the 512-bit kernel only: off its route, or with the AVX2
	// kernels off (the switch the tests use to get the Go reference), no
	// kernel runs and the pass is reported as not done.
	for _, c := range []struct {
		avx2, avx512, zen4 bool
		ido                int
		what               string
	}{
		{true, true, false, 12, "not a Zen 4"},
		{true, false, true, 12, "AVX-512 off"},
		{true, true, true, 3, "ido below four"},
		{true, true, true, 1, "final pass"},
		{false, true, true, 12, "AVX2 kernels off"},
	} {
		UseStockhamAVX2, UseStockhamAVX512, AMDZen4 = c.avx2, c.avx512, c.zen4
		got = nil
		buf := make([]complex128, 6*c.ido*5)
		if StockhamPassFMA(6, c.ido, 5, buf, buf, make([]complex128, skTwLen(6, c.ido)), false, false) || len(got) != 0 {
			t.Errorf("radix 6, %s: reported done, %d kernels ran", c.what, len(got))
		}
	}
	UseStockhamAVX2 = true

	run := func(r, ido, l1 int, inverse bool) call {
		t.Helper()
		got = nil
		n := r * ido * l1
		c := make([]complex128, n)
		tw := make([]complex128, skTwLen(r, ido))
		if !StockhamPassFMA(r, ido, l1, c, c, tw, inverse, false) || len(got) != 1 {
			t.Fatalf("r=%d ido=%d: ran %d kernels", r, ido, len(got))
		}
		return got[0]
	}
	for _, c := range []struct {
		avx512, zen4 bool
		r, ido, l1   int
		inverse      bool
		who          string
	}{
		{true, true, 10, 12, 9, false, "zmm"},
		{true, true, 10, 12, 9, true, "zmm"},
		{true, true, 12, 20, 8, false, "zmm"},
		{true, true, 12, 12, 15, true, "zmm"},
		{true, true, 12, 4, 1, false, "zmm"},
		{true, true, 6, 12, 15, false, "zmm"},
		{true, true, 6, 12, 15, true, "zmm"},
		{true, true, 6, 180, 1, false, "zmm"},
		{true, true, 12, 3, 5, false, "avx2"}, // ido < 4
		{true, true, 8, 20, 9, false, "avx2"}, // no 512-bit kernel for radix 8 here
		{true, false, 10, 12, 9, false, "avx2"},
		{true, false, 12, 20, 8, false, "avx2"},
		{false, true, 12, 20, 8, false, "avx2"},
		{false, false, 10, 12, 9, true, "avx2"},
	} {
		UseStockhamAVX512, AMDZen4 = c.avx512, c.zen4
		g := run(c.r, c.ido, c.l1, c.inverse)
		if g.who != c.who || g.ido != c.ido || g.l1 != c.l1 {
			t.Errorf("avx512=%v zen4=%v r=%d ido=%d: %s kernel with ido %d l1 %d, want %s", c.avx512, c.zen4, c.r, c.ido, g.who, g.ido, g.l1, c.who)
		}
		if g.who == "zmm" {
			want := &sk512Fwd[0][0]
			if c.inverse {
				want = &sk512Inv[0][0]
			}
			if g.k != want {
				t.Errorf("r=%d inverse=%v: the 512-bit kernel got the wrong constants table", c.r, c.inverse)
			}
		}
	}
}

// TestInterposeZMMMid: the seam reports each 512-bit middle call (radix, ido,
// l1), still runs the kernel behind it, and restores the table on request.
func TestInterposeZMMMid(t *testing.T) {
	defer func(a2, a512, z4 bool, zmm [21]skPassFn) {
		UseStockhamAVX2, UseStockhamAVX512, AMDZen4, skPassZMMMid = a2, a512, z4, zmm
	}(UseStockhamAVX2, UseStockhamAVX512, AMDZen4, skPassZMMMid)
	UseStockhamAVX512, AMDZen4 = true, true
	UseStockhamAVX2 = true

	var inner, outer [][3]int
	for _, r := range []int{10, 12} {
		skPassZMMMid[r] = func(cc, ch, tw *complex128, k *float64, ido, l1 int) {
			inner = append(inner, [3]int{r, ido, l1})
		}
	}
	restore := InterposeZMMMid(func(r, ido, l1 int) { outer = append(outer, [3]int{r, ido, l1}) })
	for _, c := range [][3]int{{12, 20, 8}, {10, 12, 9}} {
		r, ido, l1 := c[0], c[1], c[2]
		buf := make([]complex128, r*ido*l1)
		StockhamPassFMA(r, ido, l1, buf, buf, make([]complex128, skTwLen(r, ido)), false, false)
	}
	want := [][3]int{{12, 20, 8}, {10, 12, 9}}
	if fmt.Sprint(inner) != fmt.Sprint(want) || fmt.Sprint(outer) != fmt.Sprint(want) {
		t.Errorf("kernels saw %v, recorder saw %v, want both %v", inner, outer, want)
	}
	restore()
	for r := range skPassZMMMid {
		if (skPassZMMMid[r] != nil) != (r == 6 || r == 10 || r == 12 || r == 15 || r == 20) {
			t.Errorf("restore: entry %d wrong", r)
		}
	}
	inner = nil
	buf := make([]complex128, 12*20*8)
	StockhamPassFMA(12, 20, 8, buf, buf, make([]complex128, skTwLen(12, 20)), false, false)
	if len(inner) != 1 || len(outer) != 2 {
		t.Errorf("after restore: kernel ran %d times, recorder grew to %d", len(inner), len(outer))
	}
}

// TestZMMMidMatchesAVX2: the 512-bit radix-10 and -12 FMA passes give the AVX2
// FMA passes' bits, signed zeros, infinities and NaN included, for every
// ido >= 4 (the multiples of four, the 2-point and 1-point tails and their
// sum) and several block counts, both directions. Runs where AVX-512 does.
func TestZMMMidMatchesAVX2(t *testing.T) {
	// hostCPU, not the raw probes: a simulated class (gofft_cpusim) without
	// these features must not run their kernels on a host that has them.
	if h := hostCPU(); !h.avx512() || !h.AVX2 || !supportsFMA() {
		t.Skip("no AVX-512F+DQ / AVX2 / FMA (on this CPU or its simulated class)")
	}
	for _, r := range []int{10, 12, 15, 20} {
		for _, ido := range []int{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 20, 21, 27, 36, 64, 67} {
			for _, l1 := range []int{1, 2, 3, 8} {
				n := r * ido * l1
				root := make([]complex128, n)
				for k := range root {
					root[k] = cmplx.Exp(complex(0, -2*math.Pi*float64(k)/float64(n)))
				}
				fwd, conj := StockhamTwiddles(r, ido, l1, root)
				for _, inverse := range []bool{false, true} {
					tw, k256, k512 := fwd, &skFwd[0][0], &sk512Fwd[0][0]
					if inverse {
						tw, k256, k512 = conj, &skInv[0][0], &sk512Inv[0][0]
					}
					cc := stridedSignal(n)
					// guard cells on both sides of each output: a write past
					// [0, n) (the 512-bit tails) shows as a changed canary.
					// The canary is a finite, distinctive pattern compared by
					// bits: sameC treats every NaN as equal, so a NaN canary
					// would hide a NaN written past the output.
					canary := complex(math.Float64frombits(0x3ff1dead0000beef), math.Float64frombits(0xbff2c0de0000f00d))
					sameBits := func(a, b complex128) bool {
						return math.Float64bits(real(a)) == math.Float64bits(real(b)) &&
							math.Float64bits(imag(a)) == math.Float64bits(imag(b))
					}
					const guard = 8
					wantB, gotB := make([]complex128, n+2*guard), make([]complex128, n+2*guard)
					for i := range wantB {
						wantB[i], gotB[i] = canary, canary
					}
					want, got := wantB[guard:guard+n], gotB[guard:guard+n]
					skPass256FMA[r](&cc[0], &want[0], &tw[0], k256, ido, l1)
					skPassZMMMid[r](&cc[0], &got[0], &tw[0], k512, ido, l1)
					for i := range want {
						if !sameC(got[i], want[i]) {
							t.Fatalf("r=%d ido=%d l1=%d inverse=%v: [%d] = %v, AVX2 FMA %v", r, ido, l1, inverse, i, got[i], want[i])
						}
					}
					for i := 0; i < guard; i++ {
						for _, j := range []int{i, guard + n + i} {
							if !sameBits(gotB[j], canary) || !sameBits(wantB[j], canary) {
								t.Fatalf("r=%d ido=%d l1=%d inverse=%v: guard cell %d written (512-bit %v, AVX2 %v)", r, ido, l1, inverse, j, gotB[j], wantB[j])
							}
						}
					}
				}
			}
		}
	}
}
