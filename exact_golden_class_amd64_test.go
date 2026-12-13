package fft

import (
	"runtime"

	"github.com/go-fft/fft/internal/kernels"
)

// noAVX2 reports a machine whose Stockham passes are all the Go reference: the
// simulated generic classes of the gofft_cpusim lane, or an x86-64 part older
// than Haswell. Powers of two then take the iterative plan, and no SIMD frame,
// fused or split kernel is routed.
func noAVX2() bool { return !kernels.UseStockhamAVX2 }

// goldenClass names the CPU class whose digests the host's Exact output is held
// to: "" for a CPU with AVX2 (the 12-runner set), "_generic" for one without,
// where every pass is the Go reference and the digests differ from the AVX2
// ones in 141 of the 269 shared cases, and "_generic_intel" for a GenuineIntel
// one without: the radix rule still follows the vendor (r8MaxPow2AMD64 and
// cascadeMinAMD64 read IntelCPU), and 7 digests (float32 and With forms at
// n=16384) differ from "_generic".
func goldenClass() string {
	if noAVX2() {
		if kernels.IntelCPU {
			return "_generic_intel"
		}
		return "_generic"
	}
	return ""
}

// goldenArch: amd64 reads its own files.
func goldenArch() string { return runtime.GOARCH }

// sharesGenericGolden: amd64 writes the generic set, it does not borrow it.
func sharesGenericGolden() bool { return false }
