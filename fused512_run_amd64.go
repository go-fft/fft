package fft

import "github.com/go-fft/fft/internal/kernels"

// fused512Run transforms 512 points with the fused kernel and reports whether
// it did (the caller falls back to its passes on false). The slices convert to
// array pointers, which panics on a short one. The other platforms' twin reports
// false.
func fused512Run(dst, src []complex128, inverse bool) bool {
	return kernels.Fused512b((*[512]complex128)(dst), (*[512]complex128)(src), inverse)
}
