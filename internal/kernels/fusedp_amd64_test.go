package kernels

import (
	"math"
	"math/cmplx"
	"math/rand"
	"testing"
)

// protos512 are the 512-point prototypes (perf/zen4-fused512).
var protos512 = []struct {
	name string
	prep func()
	run  func(dst, src *[512]complex128, inverse bool) bool
}{
	{"32x16", Fused512aPrepare, Fused512a},
	{"16x32", Fused512bPrepare, Fused512b},
	{"8x64", Fused512cPrepare, Fused512c},
	{"64x8", Fused512dPrepare, Fused512d},
}

// TestFused512Protos checks each prototype against the direct sum, both
// directions (a loose bound: this is the screening test of the experiment).
func TestFused512Protos(t *testing.T) {
	if !UseStockhamAVX512 {
		t.Skip("no AVX-512")
	}
	rng := rand.New(rand.NewSource(512))
	var x, got [512]complex128
	for i := range x {
		x[i] = complex(rng.Float64()*2-1, rng.Float64()*2-1)
	}
	for _, inverse := range []bool{false, true} {
		s := -1.0
		if inverse {
			s = 1
		}
		var want [512]complex128
		for k := range want {
			var acc complex128
			for j, v := range x {
				a := s * 2 * math.Pi * float64(j*k%512) / 512
				acc += v * complex(math.Cos(a), math.Sin(a))
			}
			want[k] = acc
		}
		for _, p := range protos512 {
			p.prep()
			if !p.run(&got, &x, inverse) {
				t.Fatalf("%s: did not run", p.name)
			}
			worst := 0.0
			for k := range want {
				worst = max(worst, cmplx.Abs(got[k]-want[k]))
			}
			if worst > 1e-11 {
				t.Errorf("%s inverse=%v: worst error %g", p.name, inverse, worst)
			}
		}
	}
}

func BenchmarkFused512Protos(b *testing.B) {
	if !UseStockhamAVX512 {
		b.Skip("no AVX-512")
	}
	rng := rand.New(rand.NewSource(512))
	x, y := new([512]complex128), new([512]complex128)
	for i := range x {
		x[i] = complex(rng.Float64()*2-1, rng.Float64()*2-1)
	}
	for _, p := range protos512 {
		p.prep()
		b.Run(p.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				p.run(y, x, false)
			}
		})
	}
}
