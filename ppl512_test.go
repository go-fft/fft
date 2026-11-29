package fft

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

// TestPPLast512: A/B of the 512-bit radix-12 final pass (kernels.ExpLast512),
// the last pass alone and the whole plan, interleaved rounds, one thread.
func TestPPLast512(t *testing.T) {
	if os.Getenv("PP_L512") == "" {
		t.Skip("PP_L512 not set")
	}
	runtime.LockOSThread()
	defer func() { kernels.ExpLast512 = false }()
	for _, n := range []int{1080, 2160, 1440} {
		for _, inv := range []bool{false, true} {
			pl := NewPlan(n)
			s := pl.sk
			in := make([]complex128, n)
			rng := rand.New(rand.NewSource(1))
			for i := range in {
				in[i] = complex(rng.Float64()-0.5, rng.Float64()-0.5)
			}
			outA := make([]complex128, n)
			outB := make([]complex128, n)
			run := func(o []complex128) {
				if inv {
					pl.IFFT(o, in)
				} else {
					pl.FFT(o, in)
				}
			}
			kernels.ExpLast512 = false
			run(outA)
			kernels.ExpLast512 = true
			run(outB)
			for i := range outA {
				if outA[i] != outB[i] {
					t.Fatalf("n=%d inv=%v: mismatch at %d: %v vs %v", n, inv, i, outA[i], outB[i])
				}
			}
			last := &s.stages[len(s.stages)-1]
			o := make([]complex128, n)
			fns := map[string]func(){
				"last": func() { last.pass(o, in, inv) },
				"plan": func() { run(o) },
			}
			for _, name := range []string{"last", "plan"} {
				f := fns[name]
				var a, b []float64
				for r := 0; r < 15; r++ {
					for _, on := range []bool{r%2 == 0, r%2 != 0} {
						kernels.ExpLast512 = on
						for j := 0; j < 5000; j++ {
							f()
						}
						const it = 100000
						t0 := time.Now()
						for j := 0; j < it; j++ {
							f()
						}
						d := float64(time.Since(t0).Nanoseconds()) / it
						if on {
							b = append(b, d)
						} else {
							a = append(a, d)
						}
					}
				}
				sort.Float64s(a)
				sort.Float64s(b)
				fmt.Printf("PPL512 n=%d inv=%v %s 256bit=%.1f 512bit=%.1f ratio=%.3f\n", n, inv, name, a[len(a)/2], b[len(b)/2], b[len(b)/2]/a[len(a)/2])
			}
		}
	}
}
