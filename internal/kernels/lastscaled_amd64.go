package kernels

// StockhamLastScaled runs the final pass (ido == 1) of a plan's inverse
// transform with the scalar s folded into its stores, and reports true; it
// reports false (and does nothing) for any pass without such a kernel, and
// when the AVX2 kernels are off. fused says the stage is an FMA plan's that
// fuses its products. The result is bit-identical to the same pass followed by
// a multiplication of every part by s (one IEEE product each), which is what
// the standalone 1/n pass of Plan.IFFT computes: the kernel is that final pass
// with a VMULPD before each store (go-asmgen LastScaled).
//
// Radices 12 and 16 have one; the other final passes keep the separate pass.
// Radix 16 has a fused twin; radix 12 has no fused final pass, so an FMA plan
// runs the plain one there. A pure function of its arguments, tested on any
// machine that runs the AVX2 kernels.
func StockhamLastScaled(r, l1 int, cc, ch []complex128, inverse, fused bool, s float64) bool {
	if r == 16 {
		if !UseStockhamAVX2 {
			return false
		}
		kernel := skLast16AVX2Scaled
		if fused {
			kernel = skLast16AVX2FMAScaled
		}
		runLastScaled(16, l1, cc, ch, inverse, kernel, s)
		return true
	}
	if r != 12 || !UseStockhamAVX2 || skLast256FMA[12] != nil {
		return false
	}
	runLastScaled(12, l1, cc, ch, inverse, skLast12AVX2Scaled, s)
	return true
}

// runLastScaled checks the lengths the radix-r kernel trusts and runs it.
func runLastScaled(r, l1 int, cc, ch []complex128, inverse bool, kernel func(cc, ch *complex128, k *float64, l1 int, s float64), s float64) {
	if l1 < 1 {
		panic("kernels: StockhamLastScaled: l1 must be at least 1")
	}
	n := r * l1
	_, _ = cc[n-1], ch[n-1]
	k, _, _ := stockhamKernels(r, 256, inverse)
	kernel(&cc[0], &ch[0], k, l1, s)
}

// StockhamLastScaledOK reports whether StockhamLastScaled can run radix r on
// this machine, so a caller can decide before it starts a transform.
func StockhamLastScaledOK(r int) bool {
	return UseStockhamAVX2 && (r == 16 || r == 12 && skLast256FMA[12] == nil)
}
