package fft

// Measurement-only harness (branch exp/plan-reorder): whole-plan factorization
// A/B for composite lengths on a Zen 4 with the 512-bit radix-10/12 middle
// passes. Never for main.

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand"
	"os"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

var prRadices = []int{2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 20}

func prEnum(n int, maxPasses int) [][]int {
	var out [][]int
	var rec func(rem int, cur []int)
	rec = func(rem int, cur []int) {
		if rem == 1 {
			out = append(out, slices.Clone(cur))
			return
		}
		if len(cur) == maxPasses {
			return
		}
		for _, r := range prRadices {
			if rem%r == 0 {
				rec(rem/r, append(cur, r))
			}
		}
	}
	rec(n, nil)
	return out
}

func prKey(f []int) string {
	s := make([]string, len(f))
	for i, v := range f {
		s[i] = strconv.Itoa(v)
	}
	return strings.Join(s, ",")
}

func prParse(s string) []int {
	var fs []int
	for _, x := range strings.Split(s, ",") {
		v, _ := strconv.Atoi(x)
		fs = append(fs, v)
	}
	return fs
}

func prBuild(n int, f []int) (p *skPlan) {
	defer func() {
		if recover() != nil {
			p = nil
		}
	}()
	return newSKPlanFactorsOpt(n, f, true)
}

func prInput(n int) (in, out []complex128) {
	in = make([]complex128, n)
	out = make([]complex128, n)
	rng := rand.New(rand.NewSource(1))
	for i := range in {
		in[i] = complex(rng.Float64()-0.5, rng.Float64()-0.5)
	}
	return
}

func prTime(p *skPlan, out, in []complex128, inv bool, it int) float64 {
	for j := 0; j < it/10+100; j++ {
		p.transform(out, in, inv)
	}
	t0 := time.Now()
	for j := 0; j < it; j++ {
		p.transform(out, in, inv)
	}
	return float64(time.Since(t0).Nanoseconds()) / float64(it)
}

func prIters(n int) int { return 40_000_000 / (n * 8) * 8 / 8 * 1 }

// TestPRScreen: every factorization of PR_N (up to PR_MAXP passes), FFT only,
// PR_ROUNDS interleaved rounds; prints sorted medians and the default's.
func TestPRScreen(t *testing.T) {
	ns := os.Getenv("PR_N")
	if ns == "" {
		t.Skip("PR_N not set")
	}
	n, _ := strconv.Atoi(ns)
	maxp := 5
	if v, _ := strconv.Atoi(os.Getenv("PR_MAXP")); v > 0 {
		maxp = v
	}
	rounds := 3
	if v, _ := strconv.Atoi(os.Getenv("PR_ROUNDS")); v > 0 {
		rounds = v
	}
	runtime.LockOSThread()
	in, out := prInput(n)
	def := NewPlan(n).sk
	ref := make([]complex128, n)
	def.transform(ref, in, false)
	var defF []int
	for _, st := range def.stages {
		defF = append(defF, st.r)
	}
	type cand struct {
		f   []int
		p   *skPlan
		res []float64
	}
	cands := []*cand{{f: defF, p: def}}
	for _, f := range prEnum(n, maxp) {
		if slices.Equal(f, defF) {
			continue
		}
		p := prBuild(n, f)
		if p == nil {
			continue
		}
		p.transform(out, in, false)
		bad := 0.0
		for i := range out {
			bad = math.Max(bad, cmplx.Abs(out[i]-ref[i]))
		}
		if bad > 1e-9 {
			fmt.Printf("PRBAD n=%d %s err=%g\n", n, prKey(f), bad)
			continue
		}
		cands = append(cands, &cand{f: f, p: p})
	}
	it := 4000
	for r := 0; r < rounds; r++ {
		for _, c := range cands {
			c.res = append(c.res, prTime(c.p, out, in, false, it))
		}
	}
	type row struct {
		k string
		m float64
	}
	var rows []row
	for _, c := range cands {
		s := slices.Clone(c.res)
		sort.Float64s(s)
		rows = append(rows, row{prKey(c.f), s[len(s)/2]})
	}
	dm := rows[0].m
	sort.Slice(rows, func(i, j int) bool { return rows[i].m < rows[j].m })
	fmt.Printf("PRDEFAULT n=%d %s %.1f ns (%d candidates)\n", n, prKey(defF), dm, len(cands))
	for i, r := range rows {
		if i >= 25 {
			break
		}
		fmt.Printf("PRSCREEN n=%d %-22s %.1f ns ratio %.3f\n", n, r.k, r.m, dm/r.m)
	}
}

// TestPRFinal: default vs PR_FACTS (";"-separated), FFT and IFFT, PR_ROUNDS
// interleaved rounds; ratio = default/candidate (>1: candidate faster).
func TestPRFinal(t *testing.T) {
	ns := os.Getenv("PR_N")
	if ns == "" || os.Getenv("PR_FACTS") == "" {
		t.Skip("PR_N/PR_FACTS not set")
	}
	n, _ := strconv.Atoi(ns)
	rounds := 15
	if v, _ := strconv.Atoi(os.Getenv("PR_ROUNDS")); v > 0 {
		rounds = v
	}
	runtime.LockOSThread()
	in, out := prInput(n)
	plans := []*skPlan{NewPlan(n).sk}
	names := []string{"default"}
	for _, f := range strings.Split(os.Getenv("PR_FACTS"), ";") {
		plans = append(plans, prBuild(n, prParse(f)))
		names = append(names, f)
	}
	for _, inv := range []bool{false, true} {
		res := make([][]float64, len(plans))
		for r := 0; r < rounds; r++ {
			for i := range plans {
				k := (i + r) % len(plans) // rotate the order
				res[k] = append(res[k], prTime(plans[k], out, in, inv, 20000))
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
		for i := range plans {
			// per-round ratio: how many rounds the candidate beat default
			win := 0
			for r := range res[i] {
				if res[i][r] < res[0][r] {
					win++
				}
			}
			fmt.Printf("PRFINAL n=%d %-4s %-18s median %.1f ns ratio %.3f wins %d/%d\n", n, dir, names[i], med(i), med(0)/med(i), win, len(res[i]))
		}
	}
}

// TestPRPass: one pass of a plan built with PR_FACTS, ns per call and per point.
func TestPRPass(t *testing.T) {
	ns := os.Getenv("PR_N")
	if ns == "" || os.Getenv("PR_PASS") == "" {
		t.Skip("PR_N/PR_PASS not set")
	}
	n, _ := strconv.Atoi(ns)
	k, _ := strconv.Atoi(os.Getenv("PR_PASS"))
	var p *skPlan
	if f := os.Getenv("PR_FACTS"); f != "" {
		p = prBuild(n, prParse(f))
	} else {
		p = NewPlan(n).sk
	}
	runtime.LockOSThread()
	in, out := prInput(n)
	st := &p.stages[k]
	var best float64 = 1e18
	for r := 0; r < 9; r++ {
		for j := 0; j < 5000; j++ {
			st.pass(out, in, false)
		}
		t0 := time.Now()
		const it = 100000
		for j := 0; j < it; j++ {
			st.pass(out, in, false)
		}
		best = math.Min(best, float64(time.Since(t0).Nanoseconds())/it)
	}
	fmt.Printf("PRPASS n=%d facts=%s pass=%d r=%d l1=%d ido=%d split=%d wide=%v best %.1f ns = %.3f ns/pt\n", n, os.Getenv("PR_FACTS"), k, st.r, st.l1, st.ido, st.split, st.wide, best, best/float64(n))
}

// TestPRPassAll: every pass of every plan in PR_FACTS (";"-separated), each
// on the output of the passes before it; best of 9 batches, ns per call.
func TestPRPassAll(t *testing.T) {
	ns := os.Getenv("PR_N")
	if ns == "" || os.Getenv("PR_ALL") == "" || os.Getenv("PR_FACTS") == "" {
		t.Skip("PR_N/PR_ALL/PR_FACTS not set")
	}
	n, _ := strconv.Atoi(ns)
	runtime.LockOSThread()
	for _, f := range strings.Split(os.Getenv("PR_FACTS"), ";") {
		p := prBuild(n, prParse(f))
		if p == nil {
			fmt.Printf("PRPASSALL n=%d facts=%s NO PLAN\n", n, f)
			continue
		}
		in, out := prInput(n)
		sum := 0.0
		for k := range p.stages {
			st := &p.stages[k]
			best := 1e18
			for r := 0; r < 9; r++ {
				for j := 0; j < 5000; j++ {
					st.pass(out, in, false)
				}
				t0 := time.Now()
				const it = 100000
				for j := 0; j < it; j++ {
					st.pass(out, in, false)
				}
				best = math.Min(best, float64(time.Since(t0).Nanoseconds())/it)
			}
			sum += best
			fmt.Printf("PRPASSALL n=%d facts=%s pass=%d r=%d l1=%d ido=%d split=%d wide=%v best %.1f ns = %.3f ns/pt\n", n, f, k, st.r, st.l1, st.ido, st.split, st.wide, best, best/float64(n))
			in, out = out, in
		}
		whole := prTime(p, out, in, false, 100000)
		fmt.Printf("PRPASSALL n=%d facts=%s sum %.1f ns whole %.1f ns\n", n, f, sum, whole)
	}
}

func TestPRList(t *testing.T) {
	if os.Getenv("PR_LIST") == "" {
		t.Skip()
	}
	for _, n := range []int{1000, 1024, 1080, 1296, 1440, 1920, 2048, 2160} {
		p := NewPlan(n)
		s := p.sk
		fmt.Printf("PRLIST n=%d sk=%v f256=%v f1024=%v f2048=%v\n", n, s != nil, p.f256, p.f1024, p.f2048)
		if s == nil {
			continue
		}
		fmt.Printf("  stages=%d zn=%v casc=%d fma=%v\n", len(s.stages), s.zn != nil, s.cascT, s.fma)
		for k, st := range s.stages {
			fmt.Printf("  pass %d: r=%d l1=%d ido=%d split=%d wide=%v fma=%v\n", k, st.r, st.l1, st.ido, st.split, st.wide, st.fma)
		}
	}
}
