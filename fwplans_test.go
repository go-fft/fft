//go:build amd64

package fft

// Measurement-only harness (branch exp/fftw-plans, never for main).
//
//	FW_LIST=1   TestFWWidths: the passes of the default plan of each length and
//	            which of them ran a 512-bit kernel (kernels.InterposeZMMMid), plus
//	            the schedule answer to "is there an n-point copy" (run/transform).
//	FW_FIRST=1  TestFWFirst: the first pass of each plan, in situ (l1 = 1,
//	            ido = n/r, n-point buffers) against the SAME kernel and stage
//	            settings (split, wide, fma) on
//	              L1   r*ido' points, l1 = 1: data and table both L1-resident;
//	              twL1 ido' small, l1' = n/(r*ido'): n points of data as in situ
//	                   but a table of (r-1)*ido' entries, L1-resident (the
//	                   "small dummy table" of the twiddle-traffic test: the kernel
//	                   reads a table of (r-1)*ido entries, so its size cannot be
//	                   shrunk without changing the pass);
//	            interleaved rounds, ns per point.

import (
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/go-fft/fft/internal/kernels"
)

func TestFWWidths(t *testing.T) {
	if os.Getenv("FW_LIST") == "" {
		t.Skip("FW_LIST not set")
	}
	for _, n := range []int{1080, 1440, 1920, 2160} {
		p := NewPlan(n)
		s := p.sk
		type call struct{ r, ido, l1 int }
		var calls []call
		restore := kernels.InterposeZMMMid(func(r, ido, l1 int) { calls = append(calls, call{r, ido, l1}) })
		in := make([]complex128, n)
		out := make([]complex128, n)
		for i := range in {
			in[i] = complex(float64(i%7), float64(i%5))
		}
		p.FFT(out, in)
		restore()
		fmt.Printf("FWPLAN n=%d stages=%d fma=%v zn=%v casc=%d takesGap=%v oddPasses=%v\n", n, len(s.stages), s.fma, s.zn != nil, s.cascT, takesGap(n), len(s.stages)%2 == 1)
		for k, st := range s.stages {
			z := false
			for _, c := range calls {
				if c.r == st.r && c.ido == st.ido && c.l1 == st.l1 {
					z = true
				}
			}
			fmt.Printf("FWPASS n=%d pass=%d r=%d l1=%d ido=%d ido%%4=%d split=%d wide=%v fma=%v zmmMid512=%v twBytes=%d\n",
				n, k, st.r, st.l1, st.ido, st.ido%4, st.split, st.wide, st.fma, z, len(st.twX)*16)
		}
	}
}

func fwStage(base skStage, n, r, ido, l1 int) skStage {
	st := base
	st.ido, st.l1 = ido, l1
	st.twX, st.twXc = kernels.StockhamTwiddles(r, ido, l1, twiddleTable(n))
	return st
}

func TestFWFirst(t *testing.T) {
	if os.Getenv("FW_FIRST") == "" {
		t.Skip("FW_FIRST not set")
	}
	runtime.LockOSThread()
	type variant struct {
		name string
		st   skStage
		pts  int
	}
	for _, n := range []int{1080, 1440, 1920, 2160} {
		base := NewPlan(n).sk.stages[0]
		r, ido := base.r, base.ido
		// ido' = a small multiple of 4 dividing n/r, as close to 16 as possible
		small := 0
		for d := 4; d <= 32; d += 4 {
			if (n/r)%d == 0 && (small == 0 || abs(d-16) < abs(small-16)) {
				small = d
			}
		}
		vs := []variant{{"insitu", base, n}}
		if small > 0 {
			vs = append(vs,
				variant{fmt.Sprintf("L1(ido=%d,l1=1)", small), fwStage(base, r*small, r, small, 1), r * small},
				variant{fmt.Sprintf("twL1(ido=%d,l1=%d)", small, n/(r*small)), fwStage(base, n, r, small, n/(r*small)), n})
		}
		// the whole family: every ido' = 4k dividing n/r, n points of data each
		for d := 8; d < n/r; d += 4 {
			if (n/r)%d == 0 && d != small {
				vs = append(vs, variant{fmt.Sprintf("twL1(ido=%d,l1=%d)", d, n/(r*d)), fwStage(base, n, r, d, n/(r*d)), n})
			}
		}
		// and the l1 = 1 family: smaller whole passes, everything scaled down
		for d := 24; d < n/r; d += 4 {
			if (n/r)%d == 0 && d != small && d >= (n/r)/6 {
				vs = append(vs, variant{fmt.Sprintf("L1fam(ido=%d,l1=1)", d), fwStage(base, r*d, r, d, 1), r * d})
			}
		}
		rng := rand.New(rand.NewSource(1))
		bufs := make([][2][]complex128, len(vs))
		for i, v := range vs {
			bufs[i][0] = make([]complex128, v.pts)
			bufs[i][1] = make([]complex128, v.pts)
			for j := range bufs[i][0] {
				bufs[i][0][j] = complex(rng.Float64()-0.5, rng.Float64()-0.5)
			}
		}
		res := make([][]float64, len(vs))
		const rounds = 15
		for rd := 0; rd < rounds; rd++ {
			for k := range vs {
				i := (k + rd) % len(vs) // rotate the order each round
				st := vs[i].st
				it := 400000 / vs[i].pts * 40
				for j := 0; j < it/10; j++ {
					st.pass(bufs[i][1], bufs[i][0], false)
				}
				t0 := time.Now()
				for j := 0; j < it; j++ {
					st.pass(bufs[i][1], bufs[i][0], false)
				}
				res[i] = append(res[i], float64(time.Since(t0).Nanoseconds())/float64(it)/float64(vs[i].pts))
			}
		}
		var ref float64
		for i, v := range vs {
			s := append([]float64{}, res[i]...)
			sort.Float64s(s)
			m := s[len(s)/2]
			if i == 0 {
				ref = m
			}
			fmt.Printf("FWFIRST n=%d r=%d insitu_ido=%d %-22s median %.4f ns/pt (min %.4f) ratio_to_insitu %.3f\n", n, r, ido, v.name, m, s[0], m/ref)
		}
	}
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
