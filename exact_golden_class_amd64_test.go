package fft

import "github.com/go-fft/fft/internal/kernels"

// goldenClass names the CPU class whose digests the host's Exact output is held
// to: "" for a CPU with AVX2 (the 12-runner set), "_generic" for one without
// (the simulated generic class of the gofft_cpusim lane, or an x86-64 part
// older than Haswell), where every pass is the Go reference and the digests
// differ from the AVX2 ones in 141 of the 269 shared cases.
func goldenClass() string {
	if !kernels.UseStockhamAVX2 {
		return "_generic"
	}
	return ""
}
