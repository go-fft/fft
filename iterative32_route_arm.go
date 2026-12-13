//go:build arm

package fft

// it32Default: on 32-bit ARM no float32 pass kernel runs, and public complex64
// plans of a power of two up to 65,536 points (it32MaxN) take the in-place
// transform (iterative32.go). On a Raspberry Pi 4 Model B (quad-core
// Cortex-A72, 32 KB L1d, 1 MB L2) running a 32-bit ARMv7 userland, one core,
// best placement against best placement of the buffers, it took 7 to 29 % less
// time than the Go Stockham passes at every power of two from 256 to 65,536
// points.
func it32Default() bool { return true }

// it32DefaultOpts: the plain radix-4 pass. With 16 FP registers it does not
// spill, and the phased pass gained nothing on the Raspberry Pi 4.
var it32DefaultOpts = it32Opts{}
