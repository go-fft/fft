package fft

import "github.com/go-fft/fft/internal/kernels"

// fused64Run and fused128Run transform 64 and 128 points with the fused kernels
// and report whether they did (the caller falls back to its passes on false).
// The slices convert to array pointers, which panics on a short one. The other
// platforms' twins report false.
func fused64Run(dst, src []complex128, inverse bool) bool {
	return kernels.Fused64((*[64]complex128)(dst), (*[64]complex128)(src), inverse)
}

func fused128Run(dst, src []complex128, inverse bool) bool {
	return kernels.Fused128((*[128]complex128)(dst), (*[128]complex128)(src), inverse)
}
