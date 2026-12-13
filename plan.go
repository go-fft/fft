package fft

import (
	"math"
	"sync"
)

//go:generate go run internal/genfused256/main.go

// A Plan is a reusable, precomputed transform of a fixed length N. Building a
// plan factors N and precomputes every twiddle factor once; the resulting
// tables are then amortized across an unbounded number of FFT/IFFT calls, so
// repeated transforms of the same length pay no sin/cos cost. Plans are
// immutable after construction and safe for concurrent use by multiple
// goroutines (the transform methods write only into the caller-supplied
// destination and per-call scratch).
//
// For one-off transforms the package-level FFT/IFFT functions are more
// convenient; they consult an internal plan cache so even they avoid
// recomputing twiddles for a length they have seen before.
type Plan struct {
	n int

	// kind selects the engine. A length is resolved by the iterative mixed-radix
	// Stockham engine (factors small enough), by Rader's algorithm (a large prime), or by
	// Bluestein (any other length with a too-large prime factor). n <= 1 is the
	// trivial copy.
	bluestein *bluesteinPlan // non-nil iff this length uses Bluestein
	sk        *skPlan        // non-nil iff this length uses mixed-radix Stockham
	rader     *raderPlan     // non-nil iff this length uses Rader
	it        *itPlan        // non-nil iff this length uses the iterative pow2 kernel

	// f256 sends execute to the fused 256-point kernel (set with sk.f256, which
	// PlanN's rows read).
	f256 bool
	// f512 does the same for the fused 512-point kernel (fused512.go).
	f512 bool
	// f1024 does the same for the fused 1024-point kernel (fused1024.go).
	f1024 bool
	// f2048 does the same for the fused 2048-point kernel (fused2048.go).
	f2048 bool
	// f64 and f128 do the same for the small fused kernels (fusedc.go). They are
	// read by execute, so every caller of execute takes the kernel with the plan:
	// the real plans of 128 and 256 points (their half, both directions), the
	// DCT-II/III (dct23), DCT-IV and MDCT halves of 64 or 128 points, the Bluestein and
	// Rader convolutions of those lengths, and PlanN's gathered lines
	// (blockedLines) when the axis keeps this plan. Only PlanN's contiguous rows
	// (contiguousLines reads the sk flags, which these are not) and its strips
	// (stripLines runs batched passes) keep the passes.
	f64, f128 bool

	ar arith // the arithmetic the plan was built for (the inverse's scaling pass follows it)
}

// pow2StockhamMax is the largest power of two routed to the Stockham engine
// instead of the iterative pow2 kernel. It is per-architecture (route_*.go)
// and a variable only so the tests can run both routes on every architecture.
var pow2StockhamMax = pow2StockhamMaxDefault()

// maxRadix bounds the largest prime factor handled by a direct radix-p
// butterfly. Factors above this make the radix-p inner DFT (O(p^2)) costlier
// than reducing the whole transform with Bluestein, so such a length is routed
// to Bluestein instead. Highly-composite lengths (products of 2,3,5,7,...) stay
// on the fast Cooley–Tukey path.
const maxRadix = 13

// NewPlan returns a transform plan for length n, precomputing all twiddle
// factors. n may be any non-negative integer; n == 0 and n == 1 produce a
// trivial plan. The same plan serves both the forward FFT and the inverse IFFT.
func NewPlan(n int) *Plan { return newPlanF(n, false) }

// NewPlanWith is NewPlan with options: o.FMA asks for an FMA plan (see
// Options.FMA), which is built where the CPU has FMA3 and is otherwise the
// plan NewPlan builds. o.Exact asks for the reference arithmetic (see
// Options.Exact): the plan NewPlan builds today, whatever the default later
// becomes; it excludes FMA (both set panics). The other fields of Options have
// no meaning for a plan and must be zero: the length is n, and the plan's
// methods take a Norm each (FFTNorm, IFFTNorm). NewPlanWith(n, Options{}) is
// NewPlan(n).
func NewPlanWith(n int, o Options) *Plan {
	return newPlanA(n, o.checkPlan("NewPlanWith"))
}

// newPlanF is newPlanA for the bool-flag API: the default plan, or the FMA one.
func newPlanF(n int, fma bool) *Plan { return newPlanA(n, arithFromFMA(fma)) }

// newPlanA is NewPlan of arithmetic a: an FMA plan fuses its Stockham passes'
// twiddle products and the convolutions of Rader and Bluestein; an Exact plan
// and its convolutions' plans are Exact ones (arith.go).
func newPlanA(n int, a arith) *Plan {
	fma := a.fused()
	p := &Plan{n: n, ar: a}
	if n <= 1 {
		return p
	}
	checkAlloc("NewPlan", n, 16) // the twiddle table and scratch of every engine
	if n&(n-1) == 0 && n > pow2StockhamMax {
		// Pure power of two: the iterative cache-friendly kernel (one bit-reversal
		// + radix-4 DIT stages, twiddles laid out for sequential reads) measured
		// faster than the recursive split-radix engine at every power-of-two length
		// on the benchmark host — it matches the operation count but wins the memory
		// schedule, which is the documented mid-range gap vs pocketfft (see
		// docs/perf-history.md and iterative.go). Route every power of two here.
		p.it = newITPlan(n)
		return p
	}
	if factorsAreSmall(n) {
		// Smooth length: the iterative Stockham passes (stockham.go) replaced the
		// recursive Cooley–Tukey engine here, 1.5–1.9× faster at N=1000…1920 on
		// the benchmark host; mixedradix.go stays as an independent test oracle.
		p.sk = newSKPlanOpt(n, fma)
		p.sk.f256 = fma && fused256Route(n)
		p.f256 = p.sk.f256
		p.sk.f512 = fma && fused512Route(n)
		p.f512 = p.sk.f512
		p.sk.f1024 = fma && fused1024Route(n)
		p.f1024 = p.sk.f1024
		p.sk.f2048 = fma && fused2048Route(n)
		p.f2048 = p.sk.f2048
		if fma {
			c := fusedCRoute(n)
			p.f64, p.f128 = c == 64, c == 128
		}
		return p
	}
	// A prime whose n-1 is 7-smooth goes to Rader (a cyclic convolution at
	// length exactly n-1); every other length with a large prime factor goes to
	// Bluestein (a linear convolution at a smooth length >= 2n-1). Measured on
	// arm64 and amd64 for every prime up to 6000, that split picks the faster
	// engine in all but a handful of cases — see rader.go.
	if isPrime(n) {
		if _, ok := convCost(n - 1); ok {
			p.rader = newRaderPlanA(n, a)
			return p
		}
	}
	p.bluestein = newBluesteinPlanA(n, a)
	return p
}

// Len reports the transform length the plan was built for.
func (p *Plan) Len() int { return p.n }

// FFT writes the forward DFT of src into dst and returns dst. dst and src must
// each have length Len(); dst may alias src. src is not modified unless it
// aliases dst.
func (p *Plan) FFT(dst, src []complex128) []complex128 {
	p.checkLen(dst, src)
	p.execute(dst, src, false)
	return dst
}

// IFFT writes the inverse DFT of src into dst (normalized by N) and returns
// dst. dst and src must each have length Len(); dst may alias src.
func (p *Plan) IFFT(dst, src []complex128) []complex128 {
	p.checkLen(dst, src)
	n := p.n
	// A default plan whose final pass has a scaled kernel folds the 1/n into its
	// stores (ifftfold_amd64.go); every other plan scales after the transform.
	if !p.ifftFolded(dst, src) {
		p.execute(dst, src, true)
		// Only the n transformed values: a longer dst keeps the rest untouched.
		scaleComplexA(dst[:n], 1/float64(n), p.ar)
	}
	return dst
}

// checkLen panics with the package's own message when dst or src is shorter
// than the plan's length, before any kernel runs: the assembly kernels trust
// the lengths they are given. Longer slices are accepted, as they always were.
func (p *Plan) checkLen(dst, src []complex128) {
	if len(dst) < p.n || len(src) < p.n {
		panic("fft: Plan slice shorter than the plan's length")
	}
}

// execute dispatches to the selected engine, leaving the unnormalized transform
// in dst.
func (p *Plan) execute(dst, src []complex128, inverse bool) {
	// The fused 256-point kernel (fused256.go) is tested here, as an expression, so
	// that fused256Run inlines into this function and the call to skPlan.transform
	// (a large function with a large frame) is skipped: that and the call chain
	// were 9 ns of 137 at 256 points (go-fft/fft#124).
	if done := p.f64 && fused64Run(dst, src, inverse) || p.f128 && fused128Run(dst, src, inverse) || p.f256 && fused256Run(dst, src, inverse) || p.f512 && fused512Run(dst, src, inverse) || p.f1024 && fused1024Run(dst, src, inverse) || p.f2048 && fused2048Run(dst, src, inverse); !done {
		n := p.n
		// Only the n points, like every other route: checkLen accepts longer
		// slices, and dst[n:] stays untouched (go-fft/fft#217).
		dst, src = dst[:n], src[:n]
		if n <= 1 {
			copy(dst, src)
			return
		}
		switch {
		case p.it != nil:
			p.it.transform(dst, src, inverse)
		case p.sk != nil:
			p.sk.transform(dst, src, inverse)
		case p.rader != nil:
			p.rader.transform(dst, src, inverse)
		default:
			p.bluestein.transform(dst, src, inverse)
		}
	}
}

// factorsAreSmall reports whether every prime factor of n is <= maxRadix, i.e.
// whether n can be handled entirely by mixed-radix Cooley–Tukey without a
// Bluestein step.
func factorsAreSmall(n int) bool {
	for _, prime := range []int{2, 3, 5, 7, 11, 13} {
		for n%prime == 0 {
			n /= prime
		}
	}
	return n == 1
}

// nextSmoothConv returns the smallest integer >= lo whose only prime factors are
// 2, 3 and 5. Such a length is handled entirely by the mixed-radix engine's
// specialized radix-2/3/4/5 butterflies (no slow general radix-p step) and is
// substantially smaller than the next power of two for the convolution sizes the
// prime engines pad to (~0.6× at N≈10⁴), so it is the cheapest linear-convolution
// length. lo >= 1.
//
// It is retained as the lower-bound helper bestConvLen searches from (and is the
// reference the radix7 test pins). The Rader/Bluestein convolution length itself
// is chosen by bestConvLen, which also admits radix-7 lengths and ranks
// candidates by a measured cost model rather than just taking the smallest.
func nextSmoothConv(lo int) int {
	if lo < 1 {
		lo = 1
	}
	for m := lo; ; m++ {
		x := m
		for x%2 == 0 {
			x /= 2
		}
		for x%3 == 0 {
			x /= 3
		}
		for x%5 == 0 {
			x /= 5
		}
		if x == 1 {
			return m
		}
	}
}

// convCost estimates the relative wall-clock cost of one Stockham FFT of a
// 7-smooth length m. It returns (cost, ok); ok is false when m is not 7-smooth
// (a prime factor above 7 would force the slow general radix pass, never a good
// convolution length). The cost is m·Σ(per-pass weight) over the passes the
// engine actually runs for m — skFactorize's radix-8/4/2/3/5/7 sequence — so the
// model follows the engine's own factorization.
//
// The weights were fitted by least squares (relative error) to the measured
// time of every 7-smooth length in [500, 45000] on two hosts — Apple M4 Max
// (arm64) and Xeon E5-2620 v3 (amd64) — and averaged; each host's own fit
// agrees with the other's within the noise. Scored on the linear-convolution
// windows [2q-1, 1.4·(2q-1)] of 260 primes q in 260..20000, the pick lands on
// average 4.3% (arm64) / 2.6% (amd64) above the measured-fastest length in its
// window, median exactly on it. The weights calibrated for the recursive engine
// this replaced were 26% / 13% above, worse than just taking the smallest
// smooth length (11% / 9%). Measured 2026-09-29.
func convCost(m int) (float64, bool) {
	x := m
	for _, p := range []int{2, 3, 5, 7} {
		for x%p == 0 {
			x /= p
		}
	}
	if x != 1 {
		return 0, false
	}
	cost := 0.0
	// The radices of the cost model's fit: radix16Table, which came later,
	// changes a few powers of two that the weights were not fitted on.
	for _, r := range skFactorizeOrder(m, oddRadicesFirst) {
		cost += passWeight[r]
	}
	return float64(m) * cost, true
}

// passWeight is the fitted relative cost per point of one Stockham pass of
// each radix (see convCost), normalized to radix 4.
var passWeight = map[int]float64{8: 1.51, 4: 1.0, 2: 1.11, 3: 1.05, 5: 1.44, 7: 1.93}

// bestConvLen returns the cheapest 7-smooth convolution length >= lo for
// Bluestein's linear convolution. It scans the window [lo, ⌈1.4·lo⌉]
// of 7-smooth candidates and returns the one minimizing convCost. The lower
// bound lo is the linear-convolution minimum (2N-1 for a length-N transform); the 1.4× window is wide enough to always contain a highly
// 2/4-composite length yet narrow enough that a larger-but-smoother length never
// out-costs the small dense ones. lo >= 1.
//
// The window is guaranteed non-empty: the largest ratio between consecutive
// 7-smooth integers is < 1.4 for every lo >= 1 (verified exhaustively up to far
// beyond any convolution length the prime engines produce), so the loop always
// finds at least one candidate and best is always assigned.
//
// Ranking by the cost model rather than taking the smallest smooth length is
// what the measurements behind convCost support: over 260 prime windows the
// smallest length was 9–11% slower than the fastest on average, the cost-model
// pick 3–4%.
func bestConvLen(lo int) int {
	if lo < 1 {
		lo = 1
	}
	hi := lo + (lo*4+9)/10 // ⌈1.4·lo⌉ upper bound for the candidate window
	best := lo
	bestCost, _ := convCost(lo)
	haveBest := false
	for m := lo; m <= hi; m++ {
		c, ok := convCost(m)
		if !ok {
			continue
		}
		if !haveBest || c < bestCost {
			best, bestCost, haveBest = m, c, true
		}
	}
	return best
}

// factorize splits n into an ordered list of radices, preferring 4 over 2·2 (a
// radix-4 butterfly needs fewer multiplies than two radix-2 stages) and pulling
// out small primes in ascending order. Every returned factor is <= maxRadix and
// their product is n. factorsAreSmall(n) must hold.
func factorize(n int) []int {
	var f []int
	// Pull out 4s first (radix-4 is cheaper than 2·2), leaving at most one 2.
	for n%4 == 0 {
		f = append(f, 4)
		n /= 4
	}
	for _, prime := range []int{2, 3, 5, 7, 11, 13} {
		for n%prime == 0 {
			f = append(f, prime)
			n /= prime
		}
	}
	return f
}

// --- package-level plan cache -------------------------------------------------

// planCache memoizes plans by length so the convenience FFT/IFFT functions and
// the RFFT/IRFFT helpers avoid rebuilding twiddle tables for a repeated length.
// It is keyed by n only (a plan serves both directions), bounded implicitly by
// the set of distinct lengths the program uses.
var (
	planMu    sync.Mutex
	planCache = map[int]*Plan{}
	// planCacheFMA holds the FMA plans (cachedPlanF).
	planCacheFMA = map[int]*Plan{}
	// planCacheExact holds the Exact plans (cachedPlanA).
	planCacheExact = map[int]*Plan{}
	// planCachePlain holds the NoFMA plans (cachedPlanA).
	planCachePlain = map[int]*Plan{}
)

// cachedPlan returns a shared plan for length n, building and memoizing it on
// first use. The returned plan is immutable and safe for concurrent transforms.
//
// The plan is built *outside* the cache lock: NewPlan for a prime length itself
// re-enters cachedPlan to build the power-of-two/smooth convolution sub-plan its
// Rader/Bluestein engine uses, so holding the lock across NewPlan would
// self-deadlock. Building unlocked admits a benign race where two goroutines
// construct the same length concurrently; plans are immutable and identical, so
// either may win the store with no observable difference.
func cachedPlan(n int) *Plan { return cachedPlanWith(n, NewPlan) }

// cachedPlanWith is cachedPlan with the plan builder passed in, so a test can
// make "another goroutine stored a plan while this one was building" happen
// on purpose (TestCachedPlanKeepsTheFirstStored). Left to concurrent tests,
// that branch was covered on some runs and not others, and the 100% gate
// passed or failed by chance.
func cachedPlanWith(n int, build func(int) *Plan) *Plan { return cachedPlanIn(planCache, n, build) }

// cachedPlanF is cachedPlan for an FMA plan when fma is set (already
// resolved by fmaOn): FMA plans have a cache of their own, planCacheFMA, so
// that a length never gets the other kind of plan.
func cachedPlanF(n int, fma bool) *Plan { return cachedPlanA(n, arithFromFMA(fma)) }

// cachedPlanA is cachedPlan for arithmetic a: each arithmetic has a cache of
// its own, so that a length never gets a plan of another one.
func cachedPlanA(n int, a arith) *Plan {
	switch a {
	case arithFMA:
		return cachedPlanIn(planCacheFMA, n, newPlanFMA)
	case arithExact:
		return cachedPlanIn(planCacheExact, n, newPlanExact)
	case arithPlain:
		return cachedPlanIn(planCachePlain, n, newPlanPlain)
	}
	return cachedPlan(n)
}

// newPlanFMA builds an FMA plan.
func newPlanFMA(n int) *Plan { return newPlanA(n, arithFMA) }

// newPlanExact builds an Exact plan.
func newPlanExact(n int) *Plan { return newPlanA(n, arithExact) }

// newPlanPlain builds a NoFMA plan.
func newPlanPlain(n int) *Plan { return newPlanA(n, arithPlain) }

// cachedPlanIn is cachedPlanWith on the cache given.
func cachedPlanIn(cache map[int]*Plan, n int, build func(int) *Plan) *Plan {
	planMu.Lock()
	p, ok := cache[n]
	planMu.Unlock()
	if ok {
		return p
	}
	p = build(n)
	planMu.Lock()
	if existing, ok := cache[n]; ok {
		p = existing
	} else {
		cache[n] = p
	}
	planMu.Unlock()
	return p
}

// twiddleTable returns the n forward roots of unity exp(-2πi·k/n), k=0..n-1.
func twiddleTable(n int) []complex128 {
	t := make([]complex128, n)
	for k := 0; k < n; k++ {
		ang := -2 * math.Pi * float64(k) / float64(n)
		t[k] = complex(math.Cos(ang), math.Sin(ang))
	}
	return t
}
