package kernels

// StockhamLastScaled runs the final pass (ido == 1) of an FMA plan's inverse
// transform with the scalar s folded into its stores, and reports true; it
// reports false (and does nothing) for any pass without such a kernel, and
// when the AVX2 kernels are off. The result is bit-identical to the same pass
// followed by a multiplication of every part by s (one IEEE product each), which
// is what the standalone 1/n pass of Plan.IFFT computes: the kernel is the
// plain radix-12 final pass (it has no FMA twin) with a VMULPD before each
// store (go-asmgen LastScaled).
//
// Only radix 12 has one so far; the other final passes keep the separate
// pass. A pure function of its arguments, tested on any machine that runs the
// AVX2 kernels.
func StockhamLastScaled(r, l1 int, cc, ch []complex128, inverse bool, s float64) bool {
	if r != 12 || !UseStockhamAVX2 || skLast256FMA[12] != nil {
		return false
	}
	if l1 < 1 {
		panic("kernels: StockhamLastScaled: l1 must be at least 1")
	}
	n := 12 * l1
	_, _ = cc[n-1], ch[n-1] // the kernel trusts these lengths
	k, _, _ := stockhamKernels(12, 256, inverse)
	skLast12AVX2Scaled(&cc[0], &ch[0], k, l1, s)
	return true
}

// StockhamLastScaledOK reports whether StockhamLastScaled can run radix r on
// this machine, so a caller can decide before it starts a transform.
func StockhamLastScaledOK(r int) bool {
	return r == 12 && UseStockhamAVX2 && skLast256FMA[12] == nil
}
