package kernels

// ReadHighZ stores Z16..Z31 into out, 64 bytes each, as they stand when it is
// called (highz_amd64.s, written by asmgen/amd64/gen.go). For tests: the fused
// kernels zero those registers before they return, because VZEROUPPER does not
// clean them and code that runs next in the process can pay for it
// (go-asmgen#56). It executes AVX-512F instructions: call it only where
// UseStockhamAVX512 is true.
//
// It lives in a non-test file because Go cannot put assembly in a _test file.
// Nothing outside the tests calls it, so the linker drops it (and its assembly)
// from user binaries as dead code.
//
//go:noescape
func ReadHighZ(out *[16][8]uint64)
