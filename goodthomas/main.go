// Command goodthomas is a measurement-only prototype: a whole-length
// Good-Thomas (prime-factor, CRT) FFT built from PUBLIC go-fft plans, timed
// stage by stage against NewPlan(n). It lives outside the library.
//
//	goodthomas -drive -core 4 -rounds 7     # parent: interleaves fresh children
//	goodthomas -child base -n 2160          # child: one fresh process
//	goodthomas -child split -n 2160 -n1 16  # child: stages of N1 x N2
package main

import (
	"flag"
	"fmt"
	"math"
	"math/cmplx"
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/go-fft/fft"
)

func bench(f func()) float64 {
	n := 1
	for {
		t := time.Now()
		for i := 0; i < n; i++ {
			f()
		}
		if time.Since(t) > 10*time.Millisecond {
			break
		}
		n *= 2
	}
	r := make([]float64, 11)
	for k := range r {
		t := time.Now()
		for i := 0; i < n; i++ {
			f()
		}
		r[k] = float64(time.Since(t).Nanoseconds()) / float64(n)
	}
	sort.Float64s(r)
	return r[len(r)/2]
}

func inv(a, m int) int {
	for x := 1; x < m; x++ {
		if a*x%m == 1%m {
			return x
		}
	}
	return 0
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

func randIn(n int) []complex128 {
	x := make([]complex128, n)
	s := uint64(88172645463325252)
	for i := range x {
		s ^= s << 13
		s ^= s >> 7
		s ^= s << 17
		a := float64(s>>11)/float64(1<<53) - 0.5
		s ^= s << 13
		s ^= s >> 7
		s ^= s << 17
		b := float64(s>>11)/float64(1<<53) - 0.5
		x[i] = complex(a, b)
	}
	return x
}

func childBase(n int) {
	p := fft.NewPlan(n)
	x := randIn(n)
	y := make([]complex128, n)
	fmt.Printf("base %.1f\n", bench(func() { p.FFT(y, x) }))
}

func childSplit(n, n1 int) {
	n2 := n / n1
	if n1*n2 != n || gcd(n1, n2) != 1 {
		fmt.Fprintln(os.Stderr, "not coprime")
		os.Exit(2)
	}
	// Input map (sum/Ruritanian form): n = (a*N2 + b*N1) mod N, a<N1, b<N2.
	// Output map (CRT): k = (k1*N2*inv(N2,N1) + k2*N1*inv(N1,N2)) mod N, k1<N1, k2<N2.
	// Then X[k] = sum_{a,b} x[n] w_N1^{a k1} w_N2^{b k2}: a plain 2-D DFT.
	in := make([]int32, n)
	for a := 0; a < n1; a++ {
		for b := 0; b < n2; b++ {
			in[a*n2+b] = int32((a*n2 + b*n1) % n)
		}
	}
	e1 := n2 * inv(n2%n1, n1)
	e2 := n1 * inv(n1%n2, n2)
	out := make([]int32, n) // index k2*N1+k1
	for k2 := 0; k2 < n2; k2++ {
		for k1 := 0; k1 < n1; k1++ {
			out[k2*n1+k1] = int32((k1*e1 + k2*e2) % n)
		}
	}
	x := randIn(n)
	A := make([]complex128, n) // gathered, row a has N2 entries
	B := make([]complex128, n) // after N1 FFTs of length N2
	C := make([]complex128, n) // transposed: row k2 has N1 entries
	D := make([]complex128, n) // after N2 FFTs of length N1
	y := make([]complex128, n)

	p2 := fft.NewPlan(n2)
	p1 := fft.NewPlan(n1)
	gather := func() {
		for i, j := range in {
			A[i] = x[j]
		}
	}
	rows := func() {
		for a := 0; a < n1; a++ {
			p2.FFT(B[a*n2:(a+1)*n2], A[a*n2:(a+1)*n2])
		}
	}
	trans := func() {
		for a := 0; a < n1; a++ {
			for b := 0; b < n2; b++ {
				C[b*n1+a] = B[a*n2+b]
			}
		}
	}
	cols := func() {
		for b := 0; b < n2; b++ {
			p1.FFT(D[b*n1:(b+1)*n1], C[b*n1:(b+1)*n1])
		}
	}
	scatter := func() {
		for i, j := range out {
			y[j] = D[i]
		}
	}
	gather()
	rows()
	trans()
	cols()
	scatter()
	ref := make([]complex128, n)
	fft.NewPlan(n).FFT(ref, x)
	var emax, rmax float64
	for i := range ref {
		emax = math.Max(emax, cmplx.Abs(y[i]-ref[i]))
		rmax = math.Max(rmax, cmplx.Abs(ref[i]))
	}
	// PlanN 2-D (library's own row+column engine) on the gathered array.
	p2d := fft.NewPlanN(n1, n2)
	E := make([]complex128, n)
	p2d.FFT(E, A)
	var e2d float64
	for k2 := 0; k2 < n2; k2++ {
		for k1 := 0; k1 < n1; k1++ {
			e2d = math.Max(e2d, cmplx.Abs(E[k1*n2+k2]-ref[out[k2*n1+k1]]))
		}
	}
	fmt.Printf("err %.3e err2d %.3e\n", emax/rmax, e2d/rmax)
	fmt.Printf("gather %.1f\n", bench(gather))
	fmt.Printf("rows %.1f\n", bench(rows))
	fmt.Printf("trans %.1f\n", bench(trans))
	fmt.Printf("cols %.1f\n", bench(cols))
	fmt.Printf("scatter %.1f\n", bench(scatter))
	fmt.Printf("plan2d %.1f\n", bench(func() { p2d.FFT(E, A) }))
	fmt.Printf("full %.1f\n", bench(func() { gather(); rows(); trans(); cols(); scatter() }))
}

type cfg struct{ n, n1 int }

// pinTool is the program that pins a child to one core (replaceable in tests).
var pinTool = "taskset"

func runChild(core int, args ...string) map[string]float64 {
	a := append([]string{"-c", strconv.Itoa(core), os.Args[0], "-child"}, args...)
	c := exec.Command(pinTool, a...)
	c.Env = append(os.Environ(), "GOMAXPROCS=1")
	b, err := c.CombinedOutput()
	if err != nil {
		fmt.Fprintf(os.Stderr, "child %v: %v\n%s", args, err, b)
		return nil
	}
	m := map[string]float64{}
	for _, l := range strings.Split(string(b), "\n") {
		f := strings.Fields(l)
		if len(f) == 2 {
			v, e := strconv.ParseFloat(f[1], 64)
			if e == nil {
				m[f[0]] = v
			}
		} else if len(f) == 4 && f[0] == "err" {
			v, _ := strconv.ParseFloat(f[1], 64)
			w, _ := strconv.ParseFloat(f[3], 64)
			m["err"], m["err2d"] = v, w
		}
	}
	return m
}

func med(v []float64) float64 {
	sort.Float64s(v)
	return v[len(v)/2]
}

func drive(core, rounds int) {
	lens := map[int][]int{
		2160: {16, 135, 27, 80, 5, 432},
		1440: {32, 45, 9, 160, 5, 288},
		1080: {8, 135, 27, 40, 5, 216},
	}
	order := []int{2160, 1440, 1080}
	var cfgs []cfg
	for _, n := range order {
		for _, a := range lens[n] {
			cfgs = append(cfgs, cfg{n, a})
		}
	}
	base := map[int][]float64{}
	res := map[cfg]map[string][]float64{}
	for r := 0; r < rounds; r++ {
		for _, n := range order {
			if m := runChild(core, "base", "-n", strconv.Itoa(n)); m != nil {
				base[n] = append(base[n], m["base"])
			}
			for _, a := range lens[n] {
				c := cfg{n, a}
				m := runChild(core, "split", "-n", strconv.Itoa(n), "-n1", strconv.Itoa(a))
				if m == nil {
					continue
				}
				if res[c] == nil {
					res[c] = map[string][]float64{}
				}
				for k, v := range m {
					res[c][k] = append(res[c][k], v)
				}
			}
		}
	}
	fmt.Printf("# rounds=%d core=%d GOMAXPROCS=1 medians over rounds of per-process medians (ns)\n", rounds, core)
	fmt.Printf("%-5s %-8s %7s %7s %7s %7s %7s | %8s %8s %8s | %6s %6s %6s %6s | %s\n",
		"n", "N1xN2", "gather", "rows", "trans", "cols", "scatter", "base", "sub", "plan2d", "sub/b", "2d/b", "+perm", "full/b", "err")
	for _, c := range cfgs {
		m := res[c]
		if m == nil {
			continue
		}
		b := med(base[c.n])
		g, ro, tr, co, sc, p2 := med(m["gather"]), med(m["rows"]), med(m["trans"]), med(m["cols"]), med(m["scatter"]), med(m["plan2d"])
		full := med(m["full"])
		sub := ro + co
		perm := g + tr + sc
		fmt.Printf("%-5d %-8s %7.0f %7.0f %7.0f %7.0f %7.0f | %8.0f %8.0f %8.0f | %6.3f %6.3f %6.3f %6.3f | %.1e/%.1e\n",
			c.n, fmt.Sprintf("%dx%d", c.n1, c.n/c.n1), g, ro, tr, co, sc, b, sub, p2,
			sub/b, p2/b, (sub+perm)/b, full/b, med(m["err"]), med(m["err2d"]))
	}
}

func main() {
	child := flag.String("child", "", "base|split")
	n := flag.Int("n", 0, "length")
	n1 := flag.Int("n1", 0, "first factor")
	dr := flag.Bool("drive", false, "run the whole matrix")
	core := flag.Int("core", 4, "core to pin")
	rounds := flag.Int("rounds", 7, "interleaved rounds")
	flag.Parse()
	runtime.GOMAXPROCS(1)
	switch {
	case *dr:
		drive(*core, *rounds)
	case *child == "base":
		childBase(*n)
	case *child == "split":
		childSplit(*n, *n1)
	default:
		flag.Usage()
		os.Exit(2)
	}
}
