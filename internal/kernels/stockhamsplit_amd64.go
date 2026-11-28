package kernels

import "math"

// The split layout on amd64 (genStockhamSplit, stockhamsplit_amd64.s): a run
// of consecutive passes of a split radix keeps its data block-split between
// them. Four points 4q .. 4q+3 occupy the 64 bytes they occupy interleaved,
// as re(4q), re(4q+2), re(4q+1), re(4q+3), then the imaginary parts in the
// same order: the order VUNPCKLPD and VUNPCKHPD give two interleaved YMM
// loads, one in-lane shuffle per register each way. A YMM register then
// holds one part of four points, so the ±i rotations need no shuffle and a
// twiddle product is four multiplies and two adds per four points with no
// shuffle at all. The arithmetic is the interleaved kernels', so the result
// is the same bits.

// The layout modes splitModes assigns: the first pass of a run reads
// interleaved and writes split, the passes between are split on both sides,
// the last reads split and writes interleaved, and a run of one pass reads
// and writes interleaved (it splits its points on loading and joins them on
// storing).
const (
	splitOut  = 1
	splitBoth = 2
	splitIn   = 3
	splitNone = 4
)

// UseStockhamSplit reports whether plans built from now on keep their data
// split between passes (StockhamSplitModes); splitDefault decides. A
// variable so the tests can turn it on and off; a plan keeps the layout it
// was built with, and its passes all fall back to Go, interleaved, when
// UseStockhamAVX2 is off.
var UseStockhamSplit = detectedDispatch.Split

// splitDefault turns the split layout on with the AVX2 kernels, except where
// the AVX-512 kernels run (the 512-bit split layout, UseStockhamSplit512,
// serves them) and the CPU is not a Zen 4, whose 512-bit passes ran slower
// than the 256-bit split ones up to 65536 points (Round 49; the fft package
// keeps the layout to those lengths, route_amd64.go). Round 23 measured it on
// Zen 3; Round 29 on Haswell, the AVX2-only Intel core, which had kept it off
// until then. A pure function, tested on any machine.
func splitDefault(avx2, avx512, zen4 bool) bool { return avx2 && (!avx512 || zen4) }

// splitK holds the split kernels' constants, one 32-byte row each (the
// split* offsets in gen.go): √2/2, and −0, the sign flip; then (Round 36)
// the radix-3 and radix-5 bodies' 0.5, sin(2π/3), cos(2π/5), cos(4π/5),
// sin(2π/5), sin(4π/5): skConst's rows 1 to 6, the Go passes' values.
// Then (Round 42) the radix-32 kernels' cosines C_k = cos(kπ/16), k = 1 ..
// 7 (R32Cos).
var splitK = [15][4]float64{
	{0.707106781186547524400844362104849, 0.707106781186547524400844362104849, 0.707106781186547524400844362104849, 0.707106781186547524400844362104849},
	{math.Copysign(0, -1), math.Copysign(0, -1), math.Copysign(0, -1), math.Copysign(0, -1)},
	skFwd[1], skFwd[2], skFwd[3], skFwd[4], skFwd[5], skFwd[6],
	r32Row(1), r32Row(2), r32Row(3), r32Row(4), r32Row(5), r32Row(6), r32Row(7),
}

// r32Row is a split constants row of R32Cos[k].
func r32Row(k int) [4]float64 { return [4]float64{R32Cos[k], R32Cos[k], R32Cos[k], R32Cos[k]} }

// The split kernels by radix and mode, per direction.
var (
	skSplitFwd = [9][5]skPassFn{
		4: {splitOut: skSplit4ISFwd, splitBoth: skSplit4SSFwd, splitIn: skSplit4SIFwd, splitNone: skSplit4IIFwd},
		8: {splitOut: skSplit8ISFwd, splitBoth: skSplit8SSFwd, splitIn: skSplit8SIFwd, splitNone: skSplit8IIFwd},
		3: {splitOut: skSplit3ISFwd, splitBoth: skSplit3SSFwd, splitIn: skSplit3SIFwd, splitNone: skSplit3IIFwd},
		5: {splitOut: skSplit5ISFwd, splitBoth: skSplit5SSFwd, splitIn: skSplit5SIFwd, splitNone: skSplit5IIFwd},
	}
	skSplitInv = [9][5]skPassFn{
		4: {splitOut: skSplit4ISInv, splitBoth: skSplit4SSInv, splitIn: skSplit4SIInv, splitNone: skSplit4IIInv},
		8: {splitOut: skSplit8ISInv, splitBoth: skSplit8SSInv, splitIn: skSplit8SIInv, splitNone: skSplit8IIInv},
		3: {splitOut: skSplit3ISInv, splitBoth: skSplit3SSInv, splitIn: skSplit3SIInv, splitNone: skSplit3IIInv},
		5: {splitOut: skSplit5ISInv, splitBoth: skSplit5SSInv, splitIn: skSplit5SIInv, splitNone: skSplit5IIInv},
	}
)

// ZmSplitOdd lets splitModes put radix-3 and radix-5 passes in a split run
// (Round 36, measured on Zen 3 only): on where the CPU is not Intel's. A
// variable so the tests can take both routes on any machine; a plan keeps
// the modes it was built with, and the kernels run either way.
var ZmSplitOdd = !IntelCPU

// zmSplitRun reports whether splitModes puts a pass of radix r with ido
// points per block in a split run: splitPass, and for radix 3 and 5
// ZmSplitOdd.
func zmSplitRun(r, ido int) bool {
	return splitPass(r, ido) && (ZmSplitOdd || r != 3 && r != 5)
}

// splitPass reports whether a split kernel runs a pass of radix r with ido
// points per block: a radix with a split body, and ido a positive multiple of
// four, so every stream starts on a four-point block.
//
// Radix 32 (Round 42) has split kernels for FMA plans only, which are the
// only plans with radix-32 passes.
func splitPass(r, ido int) bool {
	return (r == 32 || r >= 0 && r < len(skSplitFwd) && skSplitFwd[r][splitBoth] != nil) && ido >= 4 && ido%4 == 0
}

// StockhamSplitModes returns, for the passes of one transform (pass k of
// radix r[k], ido[k], l1[k]), the layout mode of each: splitModes when
// UseStockhamSplit is on, all zeros (interleaved throughout) otherwise. Where
// the 512-bit layout runs, a power of two takes it (intelSplitModes512) and a
// composite of at most clCompSplitMax points the 256-bit one when
// ClCompSplit256 is on.
func StockhamSplitModes(r, ido, l1 []int) []uint8 {
	if intelSplit512On() {
		if n := clLen(r, ido); n&(n-1) != 0 {
			return splitModes(r, ido, ClCompSplit256 && n <= clCompSplitMax)
		}
		return intelSplitModes512(r, ido)
	}
	return splitModes(r, ido, UseStockhamSplit)
}

// ClCompSplit256 lets the composites take the 256-bit split layout on a CPU
// where the 512-bit one serves the powers of two (Round 31, Cascade Lake).
// The 512-bit kernels run powers of two only, so the composites ran their
// radix-4 and radix-8 passes interleaved there. With Round 29's composite
// rule, every n = 2^e·3^a·5^b up to 16384 (e >= 1, a+b >= 1), five rotated
// rounds: the rule interleaved ran 1.086× as fast as Round 24's (geometric
// mean) with six lengths below 0.98, and split 1.093× with none below 0.984.
// Above 16384 (fifteen lengths to 10^6, seven rounds) the layout did not pay
// (0.916–1.011), so clCompSplitMax bounds it. A variable so the tests can
// turn it off.
var ClCompSplit256 = true

// clCompSplitMax is the longest composite ClCompSplit256 splits.
const clCompSplitMax = 1 << 14

// clLen is the length of the transform whose passes have radices r and ido
// (the first pass has l1 = 1), 0 for none.
func clLen(r, ido []int) int {
	if len(r) == 0 {
		return 0
	}
	return r[0] * ido[0]
}

// splitModes gives every maximal run of consecutive passes that splitPass
// accepts its modes (splitOut, splitBoth…, splitIn; splitNone for a run of
// one) and every other pass 0. The final pass (ido == 1) is never split: it
// runs the interleaved kernel, of any radix, on the interleaved data the run
// before it wrote. A pure function, tested on any machine.
func splitModes(r, ido []int, on bool) []uint8 {
	modes := make([]uint8, len(r))
	if !on {
		return modes
	}
	for k := 0; k < len(r); {
		if !zmSplitRun(r[k], ido[k]) {
			k++
			continue
		}
		e := k + 1
		for e < len(r) && zmSplitRun(r[e], ido[e]) {
			e++
		}
		if e-k == 1 {
			modes[k] = splitNone
		} else {
			modes[k] = splitOut
			for m := k + 1; m < e-1; m++ {
				modes[m] = splitBoth
			}
			modes[e-1] = splitIn
		}
		k = e
	}
	return modes
}

// StockhamSplitTwiddles is StockhamTwiddles for a split pass: per group of
// four points i0 .. i0+3 and per j = 1 .. r-1, the real parts of twiddle j in
// the block order (i0, i0+2, i0+1, i0+3), then the imaginary parts, 64 bytes
// that the kernel loads as two registers. It is stored as complex128 for the
// plan's sake, two float64s per element, (r-1)·ido elements as interleaved.
func StockhamSplitTwiddles(r, ido, l1 int, root []complex128) (fwd, conj []complex128) {
	if intelSplit512On() {
		// The 512-bit layout, which StockhamSplitModes gave the passes.
		return intelSplitTwiddles512(r, ido, l1, root)
	}
	return clSplitTwiddles256(r, ido, l1, root)
}

// StockhamSplitTwiddlesFor is StockhamSplitTwiddles for a pass of the given
// split mode: the 512-bit layout's twiddles for its modes, the 256-bit
// layout's for the others. Where the 512-bit layout runs, the composites
// take the 256-bit one (ClCompSplit256), so the mode, not the machine,
// says which.
func StockhamSplitTwiddlesFor(mode uint8, r, ido, l1 int, root []complex128) (fwd, conj []complex128) {
	if mode > splitNone {
		return intelSplitTwiddles512(r, ido, l1, root)
	}
	return clSplitTwiddles256(r, ido, l1, root)
}

// ZMMExpModes (exp/r12-zmm) rewrites a plan's split modes for the radix-8
// passes. GOFFT_R12ZMM=2: a radix-8 pass with ido >= 4 that ran a 256-bit
// split kernel (the end of a run, splitIn, or a run of one, splitNone) runs
// interleaved instead, on the 512-bit radix-8 pass; the pass before it, if
// it was in the run, now writes interleaved (splitBoth becomes splitIn,
// splitOut becomes splitNone). GOFFT_R12ZMM=3: a run of one with ido a
// multiple of eight takes the 512-bit split kernel (same layout and twiddle
// order as the 512-bit split plans). The slice is changed in place.
func ZMMExpModes(r, ido []int, modes []uint8) []uint8 {
	if !useRadix12ZMM {
		return modes
	}
	for k := range modes {
		if r[k] != 8 || ido[k] < 4 {
			continue
		}
		switch {
		case zmmVariant == "3" && modes[k] == splitNone && intelSplitPass512(r[k], ido[k]):
			modes[k] = intelSplit512Base + splitNone
		case zmmVariant == "2" && (modes[k] == splitIn || modes[k] == splitNone):
			if modes[k] == splitIn && k > 0 {
				switch modes[k-1] {
				case splitBoth:
					modes[k-1] = splitIn
				case splitOut:
					modes[k-1] = splitNone
				}
			}
			modes[k] = 0
		}
	}
	return modes
}

// clSplitTwiddles256 is the 256-bit layout's StockhamSplitTwiddles.
func clSplitTwiddles256(r, ido, l1 int, root []complex128) (fwd, conj []complex128) {
	n := len(root)
	fwd = make([]complex128, (r-1)*ido)
	conj = make([]complex128, len(fwd))
	at := 0
	for i0 := 0; i0 < ido; i0 += 4 {
		for j := 1; j < r; j++ {
			var w [4]complex128
			for q, d := range [4]int{0, 2, 1, 3} {
				w[q] = root[(j*l1*(i0+d))%n]
			}
			fwd[at] = complex(real(w[0]), real(w[1]))
			fwd[at+1] = complex(real(w[2]), real(w[3]))
			fwd[at+2] = complex(imag(w[0]), imag(w[1]))
			fwd[at+3] = complex(imag(w[2]), imag(w[3]))
			conj[at], conj[at+1] = fwd[at], fwd[at+1]
			conj[at+2] = complex(-imag(w[0]), -imag(w[1]))
			conj[at+3] = complex(-imag(w[2]), -imag(w[3]))
			at += 4
		}
	}
	return fwd, conj
}

// StockhamPassLayout is StockhamPass with the pass's layout mode from
// StockhamSplitModes; mode 0 is StockhamPass itself. It reports false, as
// StockhamPass does, when the AVX2 kernels are off: every pass of a
// transform then runs in Go, interleaved. A mode the pass cannot run (an ido
// that is not a positive multiple of four, a radix without a split kernel, an
// unknown mode, l1 < 1) panics before any kernel runs: the kernels walk whole
// four-point groups and trust the layout.
func StockhamPassLayout(mode uint8, r, ido, l1 int, cc, ch, tw []complex128, inverse, wide bool) bool {
	if mode == 0 {
		return StockhamPass(r, ido, l1, cc, ch, tw, inverse, wide)
	}
	return splitPassLayout(mode, r, ido, l1, cc, ch, tw, inverse)
}

// splitPassLayout is StockhamPassLayout for a split mode.
func splitPassLayout(mode uint8, r, ido, l1 int, cc, ch, tw []complex128, inverse bool) bool {
	if !intelSplitModeOK(mode, r, ido, l1) {
		panic("kernels: StockhamPassLayout: no split kernel for this mode, radix and ido")
	}
	n := r * ido * l1
	_, _ = cc[n-1], ch[n-1] // the kernels trust these lengths
	_ = tw[(r-1)*ido-1]     // and this one
	if !UseStockhamAVX2 {
		return false
	}
	intelSplitKernel(mode, r, inverse)(&cc[0], &ch[0], &tw[0], &splitK[0][0], ido, l1)
	return true
}

//go:noescape
func skSplit4ISFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit4SSFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit4SIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit4IIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit4ISInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit4SSInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit4SIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit4IIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8ISFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8SSFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8SIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8IIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8ISInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8SSInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8SIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit8IIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3ISFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3SSFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3SIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3IIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3ISInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3SSInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3SIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit3IIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5ISFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5SSFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5SIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5IIFwd(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5ISInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5SSInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5SIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)

//go:noescape
func skSplit5IIInv(cc, ch, tw *complex128, k *float64, ido, l1 int)
