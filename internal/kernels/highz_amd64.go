package kernels

// ReadHighZ stores Z16..Z31 into out, 64 bytes each, as they stand when it is
// called (highz_amd64.s, written by asmgen/amd64/gen.go). For tests: the fused
// kernels zero those registers before they return, because VZEROUPPER does not
// clean them and code that runs next in the process can pay for it
// (go-asmgen#56). It executes AVX-512F instructions: call it only where
// UseStockhamAVX512 is true.
//
//go:noescape
func ReadHighZ(out *[16][8]uint64)
