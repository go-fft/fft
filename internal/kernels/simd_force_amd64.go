package kernels

// ForceHostSIMD turns on every gate that AVX2 alone decides (the float64 and
// float32 Stockham, batched and untangle kernels, and FMA with it) as the
// hardware says, whatever class GOFFT_CPUSIM simulates, and returns the
// function that puts them back. ok is whether the hardware has AVX2; when it
// has not, nothing changed and the caller skips.
//
// It exists for the tests of the simulated "generic" class: the SIMD arms of
// the wrappers are reachable only with these gates on, and a class that has
// them off would otherwise leave them to the other classes' coverage. The
// AVX-512 gates, and every choice of which kernel a plan routes to, stay as the
// class set them. Not safe for concurrent use with a running transform.
func ForceHostSIMD() (restore func(), ok bool) {
	a2, s32, b32, ba2, u2, u32, fma := UseStockhamAVX2, UseStockham32, UseStockhamBatch32, UseStockhamBatchAVX2, UseUntangleAVX2, UseUntangle32, UseFMA
	h := probedCPU().AVX2
	UseStockhamAVX2, UseStockham32, UseStockhamBatch32, UseStockhamBatchAVX2, UseUntangleAVX2, UseUntangle32 = h, h, h, h, h, h
	UseFMA = h && supportsFMA()
	return func() {
		UseStockhamAVX2, UseStockham32, UseStockhamBatch32, UseStockhamBatchAVX2, UseUntangleAVX2, UseUntangle32, UseFMA = a2, s32, b32, ba2, u2, u32, fma
	}, h
}
