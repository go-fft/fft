//go:build !amd64

package fft

// fused512Run is amd64's fused kernel; here it never runs.
func fused512Run(dst, src []complex128, inverse bool) bool { return false }
