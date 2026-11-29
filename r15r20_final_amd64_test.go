//go:build amd64

package fft

// Measurement-only harness (branch exp/r15r20-zmm, never for main): the
// default plan with the 512-bit radix-15/20 passes off (v0.50.0's behaviour)
// against candidate factorizations with them on and off, FFT and IFFT,
// rotated interleaved rounds in one process.

import (
	"fmt"
	"os"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

func TestR5Final(t *testing.T) {
	ns := os.Getenv("R5_N")
	if ns == "" || os.Getenv("R5_FACTS") == "" {
		t.Skip("R5_N/R5_FACTS not set")
	}
	n, _ := strconv.Atoi(ns)
	rounds := 15
	if v, _ := strconv.Atoi(os.Getenv("R5_ROUNDS")); v > 0 {
		rounds = v
	}
	runtime.LockOSThread()
	defer kernels.SetZMM515(true)
	in, out := prInput(n)
	type cfg struct {
		name string
		p    *skPlan
		on   bool
	}
	base := NewPlan(n).sk
	if b := os.Getenv("R5_BASE"); b != "" { // v0.50.0's plan, when the table now routes elsewhere
		base = prBuild(n, prParse(b))
	}
	cfgs := []cfg{{"v0.50.0-default", base, false}}
	if os.Getenv("R5_DEFAULT") != "" { // the table-routed default of this tree
		cfgs = append(cfgs, cfg{"tree-default", NewPlan(n).sk, true})
	}
	for _, f := range strings.Split(os.Getenv("R5_FACTS"), ";") {
		p := prBuild(n, prParse(f))
		if p == nil {
			t.Fatalf("cannot build %s", f)
		}
		cfgs = append(cfgs, cfg{f + " zmm", p, true}, cfg{f + " avx2", p, false})
	}
	for _, inv := range []bool{false, true} {
		res := make([][]float64, len(cfgs))
		for r := 0; r < rounds; r++ {
			for i := range cfgs {
				k := (i + r) % len(cfgs)
				kernels.SetZMM515(cfgs[k].on)
				res[k] = append(res[k], prTime(cfgs[k].p, out, in, inv, 20000))
			}
		}
		med := func(i int) float64 {
			s := slices.Clone(res[i])
			sort.Float64s(s)
			return s[len(s)/2]
		}
		dir := "FFT"
		if inv {
			dir = "IFFT"
		}
		for i := range cfgs {
			win := 0
			for r := range res[i] {
				if res[i][r] < res[0][r] {
					win++
				}
			}
			fmt.Printf("R5FINAL n=%d %-4s %-26s median %.1f ns ratio %.3f wins %d/%d\n", n, dir, cfgs[i].name, med(i), med(0)/med(i), win, len(res[i]))
		}
	}
}
