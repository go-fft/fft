// The amd64 kernel generator is its own module so the go-asmgen version it
// generates with is pinned here, not resolved from whatever a cache holds:
// the committed .s files are reproducible only if the generator is.
module github.com/go-fft/fft/internal/kernels/asmgen/amd64

go 1.27.3

require github.com/go-asmgen/asmgen v0.30.1-0.20261129064529-5330a6dd77f6
