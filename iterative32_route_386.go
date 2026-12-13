//go:build 386

package fft

// it32Default: on 386 no float32 pass kernel runs, and public complex64 plans
// of a power of two up to 65,536 points (it32MaxN) take the in-place transform
// (iterative32.go). On a 2-vCPU AMD Zen 2 VM, one core, best placement against
// best placement of the buffers, it took 16 to 34 % less time than the Go
// Stockham passes from 256 to 16,384 points and was level with them at 32,768
// and 65,536, where the passes' time moved by up to 27 % with the placement of
// their three buffers and the transform's by up to 11 %.
func it32Default() bool { return true }

// it32DefaultOpts: the phased radix-4 pass. On 386's eight XMM registers it
// spills half as much as the plain pass (17 stack loads and stores per inner
// iteration against 36) and took 4 to 17 % less time from 256 to 16,384
// points on the same VM; level above.
var it32DefaultOpts = it32Opts{phased: true}
