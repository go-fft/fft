package fft

import (
	"sync/atomic"

	"github.com/go-fft/fft/internal/kernels"
)

// ifftFolds counts the inverse transforms that returned through the fold. It is
// a seam for tests: the folded and the separate-pass results are bit-identical
// by design, so no output tells which route ran.
var ifftFolds atomic.Int64

// ifftFolded runs the inverse transform of a default or FMA plan with the 1/n
// of IFFT folded into the stores of its final pass, and reports true; it
// reports false, having touched nothing, for every plan whose final pass has no
// scaled kernel (IFFT then runs the transform and its separate scaling pass, as
// it always did).
//
// The scaled kernel multiplies each part of every stored value by 1/n with one
// IEEE product, as the standalone pass (floats.Scale) does after the store, so
// the two are bit-identical: nothing about the plan's accuracy moves. What goes
// is a read and a write of the whole output (an estimate of the saving, not a
// measurement: timing is in docs/perf-history.md once measured).
//
// The default and the FMA plan both fold: scaleComplexA is floats.Scale for
// each, and the radix-12 final kernel has no FMA twin (StockhamLastScaledOK), so
// both run the same kernel. Exact plans (scaleComplex, a different product) and
// NoFMA plans keep the separate pass. Other platforms have no scaled kernel
// (ifftfold_other.go).
func (p *Plan) ifftFolded(dst, src []complex128) bool {
	if (p.ar != arithFMA && p.ar != arithDefault) || p.sk == nil || p.n <= 1 {
		return false
	}
	if p.f64 || p.f128 || p.f256 || p.f512 || p.f1024 || p.f2048 {
		return false
	}
	if !p.sk.runFolded(dst, src, 1/float64(p.n)) {
		return false
	}
	ifftFolds.Add(1)
	return true
}

// foldable reports whether the plan's final pass has a scaled kernel here: a
// single radix-12 final pass that runs the stages in order (no frame kernel, no
// cascade, no split layout).
func (p *skPlan) foldable() bool {
	s := len(p.stages)
	if s == 0 || p.zn != nil || p.cascT > 0 {
		return false
	}
	last := &p.stages[s-1]
	return last.ido == 1 && last.split == 0 && kernels.StockhamLastScaledOK(last.r)
}

// runFolded is run (and the loop of transform) with the final pass replaced by
// its scaled kernel: pass k writes dst when s-1-k is even, so the last pass
// lands in dst, and an odd pass count over an aliased dst goes through the
// scratch buffer's second half, as run does. A plan that is foldable ends in
// radix 12, so n is a multiple of 3 and never a power of two: the gap scratch
// (takesGap) is never in play here.
func (p *skPlan) runFolded(dst, src []complex128, scale float64) bool {
	if !p.foldable() {
		return false
	}
	bp := p.scratch.Get().(*[]complex128)
	buf := *bp
	n, s := p.n, len(p.stages)
	scr := buf[:n]
	in, even := src, dst
	if s%2 == 1 && &dst[0] == &src[0] {
		even = buf[n : 2*n]
	}
	for k := range s - 1 {
		out := scr
		if (s-1-k)%2 == 0 {
			out = even
		}
		p.stages[k].pass(out, in, true)
		in = out
	}
	last := &p.stages[s-1]
	kernels.StockhamLastScaled(last.r, last.l1, in, dst, true, scale)
	p.scratch.Put(bp)
	return true
}
