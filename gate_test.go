package fft

// Measurement-only gate harness (branch exp/r1296-zen4). Never for main.
//
// TestGateChild times one transform in this process and prints "GATE <ns>".
// TestGateDrive runs fresh processes of several binaries, pinned to one core,
// in ABBA order, and prints per-binary medians and the ratios the gate reads.

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

// gateMin is fftw_sweep.c's method: calibrate the batch to ms/3, then the
// minimum of three batches, ns per call.
func gateMin(run func(), ms float64) float64 {
	for i := 0; i < 50; i++ {
		run()
	}
	iters := 1
	for {
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			run()
		}
		if time.Since(t0).Seconds() >= ms/3000 || iters > 1<<28 {
			break
		}
		iters *= 2
	}
	best := 1e30
	for b := 0; b < 3; b++ {
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			run()
		}
		if d := float64(time.Since(t0).Nanoseconds()) / float64(iters); d < best {
			best = d
		}
	}
	return best
}

func TestGateChild(t *testing.T) {
	kind := os.Getenv("GATE_KIND")
	if kind == "" {
		t.Skip("GATE_KIND not set")
	}
	n, _ := strconv.Atoi(os.Getenv("GATE_N"))
	runtime.LockOSThread()
	var run func()
	switch kind {
	case "c2c", "ic2c":
		p := NewPlan(n)
		in := make([]complex128, n)
		out := make([]complex128, n)
		for i := range in {
			in[i] = complex(float64((i*7+1)%13)*0.1, float64((i*3+2)%11)*0.1)
		}
		if kind == "c2c" {
			run = func() { p.FFT(out, in) }
		} else {
			run = func() { p.IFFT(out, in) }
		}
	case "r2c":
		p := NewRealPlan(n)
		in := make([]float64, n)
		out := make([]complex128, n/2+1)
		for i := range in {
			in[i] = float64((i*7+1)%13) * 0.1
		}
		run = func() { p.RFFT(out, in) }
	default:
		t.Fatalf("GATE_KIND %q", kind)
	}
	fmt.Printf("GATE %.1f\n", gateMin(run, 300))
}

// gateRun starts one fresh process on the core and returns its ns.
func gateRun(t *testing.T, core, spec, kind string, n int) float64 {
	var cmd *exec.Cmd
	if rest, ok := strings.CutPrefix(spec, "fftw:"); ok {
		bin, wis, _ := strings.Cut(rest, ",")
		k := kind
		if k == "ic2c" {
			k = "c2c"
		}
		cmd = exec.Command("taskset", "-c", core, bin, k, strconv.Itoa(n), "300")
		cmd.Env = append(os.Environ(), "WIS="+wis+"-"+k+"-"+strconv.Itoa(n))
	} else {
		cmd = exec.Command("taskset", "-c", core, spec, "-test.run", "^TestGateChild$")
		cmd.Env = append(os.Environ(), "GATE_KIND="+kind, "GATE_N="+strconv.Itoa(n))
	}
	b, err := cmd.Output()
	if err != nil {
		t.Fatalf("%s: %v", spec, err)
	}
	for _, f := range strings.Fields(string(b)) {
		if v, err := strconv.ParseFloat(f, 64); err == nil {
			return v
		}
	}
	t.Fatalf("%s: no number in %q", spec, b)
	return 0
}

// TestGateDrive: GATE_BINS is "name=spec;..." (spec = a test binary, or
// "fftw:<shim>,<wisdom prefix>"); GATE_CASES is "kind:n;..."; each round runs
// the list forwards then backwards (ABBA), one fresh process each.
func TestGateDrive(t *testing.T) {
	bins := os.Getenv("GATE_BINS")
	if bins == "" {
		t.Skip("GATE_BINS not set")
	}
	core := os.Getenv("GATE_CORE")
	rounds := 10
	if v, _ := strconv.Atoi(os.Getenv("GATE_ROUNDS")); v > 0 {
		rounds = v
	}
	var names, specs []string
	for _, b := range strings.Split(bins, ";") {
		k, v, _ := strings.Cut(b, "=")
		names, specs = append(names, k), append(specs, v)
	}
	for _, c := range strings.Split(os.Getenv("GATE_CASES"), ";") {
		kind, ns, _ := strings.Cut(c, ":")
		n, _ := strconv.Atoi(ns)
		res := make([][]float64, len(specs))
		for r := 0; r < rounds; r++ {
			for i := range specs {
				res[i] = append(res[i], gateRun(t, core, specs[i], kind, n))
			}
			for i := len(specs) - 1; i >= 0; i-- {
				res[i] = append(res[i], gateRun(t, core, specs[i], kind, n))
			}
		}
		med := make([]float64, len(specs))
		for i := range specs {
			s := slices.Clone(res[i])
			sort.Float64s(s)
			med[i] = (s[(len(s)-1)/2] + s[len(s)/2]) / 2
			fmt.Printf("GATEROW core=%s %s n=%d %-8s median %.1f min %.1f max %.1f runs %d\n", core, kind, n, names[i], med[i], s[0], s[len(s)-1], len(s))
		}
		for i := 1; i < len(specs); i++ {
			fmt.Printf("GATERATIO core=%s %s n=%d %s/%s %.4f\n", core, kind, n, names[0], names[i], med[0]/med[i])
		}
	}
}
