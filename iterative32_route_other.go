//go:build !386 && !arm

package fft

// it32Default: elsewhere the complex64 plans keep the Stockham passes. On
// amd64 with AVX2 and on arm64 they run as SIMD kernels. On amd64 without
// AVX2, riscv64, loong64, ppc64le and s390x the passes run as Go code; the
// in-place transform was not measured on those CPUs.
func it32Default() bool { return false }

// it32DefaultOpts is the plain pass: what the tests get when they turn the
// route on here.
var it32DefaultOpts = it32Opts{}
