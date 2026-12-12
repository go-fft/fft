//go:build 386

package fft

// it32Default: on 386 no float32 pass kernel runs, and public complex64 plans
// of a power of two up to 65,536 points (it32MaxN) take the in-place transform
// (iterative32.go). On a 2-vCPU AMD Zen 2 VM, one core, against the best of
// five placements of the Go Stockham passes' three buffers, it took 9 to 22 %
// less time than the passes from 256 to 8,192 points and was level with them
// from 16,384 to 65,536.
func it32Default() bool { return true }
