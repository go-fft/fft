# FFTW interleave harness (n = 1024, v0.55.7)

The harness behind `../fftw-interleave-1024.txt`. The Go files carry a `.txt`
suffix so `go test ./...` in this module never builds them (the harness
downloads and builds FFTW). To run it, copy this directory out of the
repository and rename `interleave_test.go.txt`, `build_test.go.txt` and
`go.mod.txt` back to their names, move `bwd1296.c` into a `csrc/`
subdirectory (where the tests look for it), then:

    go mod tidy
    go test -v -timeout 30m -run '^TestInterleave$' .

`build_test.go.txt` holds the `sh` helper; `TestInterleave` downloads FFTW
3.3.10, checks its SHA-256, builds it with SSE2, AVX, AVX2 and FMA, links
`bwd1296.c`, and alternates FFTW and go-fft in ABBA order over six rounds.
`FFTW_INTERLEAVE_N` sets the length (default 1024).
