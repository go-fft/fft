//go:build !amd64

package fft

// fused64Run and fused128Run are amd64's fused kernels; here they never run.
func fused64Run(dst, src []complex128, inverse bool) bool { return false }

func fused128Run(dst, src []complex128, inverse bool) bool { return false }
